"""Task 12: every escalation path ends with one audit event, a valid packet and status "escalated"; the reviewer's
outcome is saved as a memory fact."""

import asyncio

import pytest

from supportsage_agent.agent import record_reviewer_outcome
from supportsage_agent.handoff import HandoffPacket
from supportsage_agent.results import ToolResult
from supportsage_agent.toolbox import ToolBox
from tests.approval_harness import TICKET, events_of, harness, reply, search
from tests.fakes import ai, tool_call


class MailDown(ToolBox):
    def send_reply(self, ticket_id, text, idempotency_key):
        return ToolResult(ok=False, error="mail_down", retryable=True)


# name -> (script, harness kwargs, setup, decide_first, expected reason, expected low_confidence)
PATHS = {
    # R18: with good evidence a plain answer is nudged once; a second plain answer is declined, not low confidence
    "declined": ([ai(search()), ai(text="Not sure."), ai(text="Not sure.")], {}, None, False,
                 "agent could not answer from the retrieved passages", False),
    "declined_weak": ([ai(search()), ai(text="Not sure.")], {"batches": ([-9.0],)}, None, False,
                      "agent could not answer from the retrieved passages", True),
    "weak_evidence": ([ai(search()), ai(reply())], {"batches": ([-9.0],)}, None, False,
                      "weak evidence: best rerank score -9.00 below -3.0", True),
    "read_failure": ([ai(tool_call("get_account", "r1"))], {}, "fail_account", False,
                     "get_account failed after retries: simulated_failure", False),
    "write_failure": ([ai(search()), ai(reply())], {"toolbox_cls": MailDown}, None, True,
                      "send_reply failed after retries: mail_down", False),
    "unknown_customer": ([ai(tool_call("get_account", "r1"))],
                         {"ticket": TICKET.model_copy(update={"customer_id": "CUST-9999"})}, None, False,
                         "customer not found", False),
    "over_limit": ([ai(tool_call("issue_refund", "w1", amount=900.0, reason="dup"))], {}, None, False,
                   "refund of $900.00 exceeds the $200.00 limit and needs a human", False),
    "invalid_calls": ([ai(tool_call("nope", "b1")), ai(tool_call("nope", "b2"))], {}, None, False,
                      "repeated invalid tool calls", False),
    "paused": ([], {}, "pause", False, "supervisor pause is on", False),
    "chat_down": ([RuntimeError("down")] * 3, {}, None, False, "chat model unavailable: RuntimeError", False),
    "step_limit": ([ai(tool_call("get_account", f"r{i}")) for i in range(12)],
                   {"settings_overrides": {"step_limit": 6}}, None, False, "step limit reached", False),
}


@pytest.mark.parametrize("path", list(PATHS))
def test_every_escalation_logs_reason_and_low_confidence(tmp_path, monkeypatch, path):
    script, kw, setup, decide_first, reason, low = PATHS[path]
    if setup == "fail_account":
        monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")

    async def go():
        async with harness(tmp_path, script, **kw) as h:
            if setup == "pause":
                h.env.control.set_paused(True)
            result = await h.run()
            if decide_first:
                result = await h.resume(await h.decide())
            st = await h.state()
            assert result.status == "escalated" and st["status"] == "escalated"
            assert isinstance(result.packet, HandoffPacket)
            HandoffPacket.model_validate(result.packet.model_dump())
            assert result.packet.reason == reason and result.packet.low_confidence is low
            assert result.packet.ticket_id == TICKET.ticket_id
            esc = events_of(h.events(), "escalation")
            assert len(esc) == 1
            assert esc[0]["reason"] == reason and esc[0]["low_confidence"] is low
            assert esc[0]["packet"] == result.packet.model_dump()
            assert not events_of(h.events(), "write_executed")

    asyncio.run(go())


def test_save_memory_still_runs_after_a_failure_escalation(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")

    async def go():
        facts = [{"facts": [{"kind": "preference", "text": "Prefers email replies"}]}]
        async with harness(tmp_path, [ai(tool_call("get_account", "r1"))], structured=facts) as h:
            assert (await h.run()).status == "escalated"
            assert h.env.memory.recall("CUST-1001") == ["preference: Prefers email replies"]

    asyncio.run(go())


# ---- reviewer outcome ----


def test_escalation_outcome_saved_as_memory_fact(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(text="Not sure."), ai(text="Not sure.")]) as h:
            result = await h.run()
            updated = record_reviewer_outcome(result.packet, h.env.audit, h.env.memory, "guess_right", "close enough")
            assert updated.outcome == {"value": "guess_right", "note": "close enough"}
            assert result.packet.outcome is None  # the stored packet is not mutated
            assert h.env.memory.recall("CUST-1001") == ["escalation_outcome: escalation outcome: guess_right"]
            assert h.env.memory.recall("CUST-1002") == []
            outcome = events_of(h.events(), "outcome")
            assert len(outcome) == 1 and outcome[0]["value"] == "guess_right"

    asyncio.run(go())


class BrokenMemory:
    def save(self, *args, **kwargs):
        raise OSError("disk full")


def test_failing_memory_save_never_fails_outcome_recording(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(text="Not sure."), ai(text="Not sure.")]) as h:
            result = await h.run()
            updated = record_reviewer_outcome(result.packet, h.env.audit, BrokenMemory(), "reassigned")
            assert updated.outcome == {"value": "reassigned", "note": ""}
            assert len(events_of(h.events(), "outcome")) == 1
            failed = events_of(h.events(), "memory_save_failed")
            assert failed and failed[-1]["error"] == "OSError"

    asyncio.run(go())


def test_outcome_with_unknown_value_raises_and_saves_nothing(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(text="Not sure."), ai(text="Not sure.")]) as h:
            result = await h.run()
            with pytest.raises(ValueError):
                record_reviewer_outcome(result.packet, h.env.audit, h.env.memory, "bogus")
            assert not any(f.startswith("escalation_outcome") for f in h.env.memory.recall("CUST-1001"))

    asyncio.run(go())


def test_outcome_without_customer_id_saves_no_fact(tmp_path):
    packet = HandoffPacket(ticket_id="T1", ticket_summary="s", customer={}, recommendation="r", evidence=[],
                           tool_trace=[], reason="x", unresolved=["y"], low_confidence=False)

    class Recorder:
        saved: list = []

        def save(self, *a):
            self.saved.append(a)
            return True

    from supportsage_agent.audit import AuditLog

    rec = Recorder()
    updated = record_reviewer_outcome(packet, AuditLog(tmp_path / "a.jsonl"), rec, "resolved_by_human")
    assert updated.outcome["value"] == "resolved_by_human" and rec.saved == []
