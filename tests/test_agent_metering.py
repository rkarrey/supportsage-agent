"""Task 13 (ruling R16): the graph records one `ticket_finished` event per ticket, with node time, total time,
token counts and cost, on every terminal path."""

import asyncio

import pytest
from langchain_core.messages import AIMessage

from supportsage_agent.agent import _GRAPH_NODES
from supportsage_agent.metering import record_finish
from supportsage_agent.metrics import recent_runs, summarize_runs
from tests.approval_harness import NO_FACTS, events_of, harness, reply, search
from tests.fakes import ai, tool_call

PRICES = {"price_in_per_mtok": 1.0, "price_out_per_mtok": 2.0}


def used(msg: AIMessage, tokens_in: int, tokens_out: int) -> AIMessage:
    usage = {"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out}
    return msg.model_copy(update={"usage_metadata": usage})


class FakeClock:
    """Epoch seconds that advance by `step` on every read; a test moves `now` to simulate a human wait."""

    def __init__(self, now: float = 1_000_000.0, step: float = 1.0):
        self.now, self.step, self.reads = now, step, 0

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        self.reads += 1
        return value


def finishes(h):
    return events_of(h.events(), "ticket_finished")


def test_resolved_ticket_writes_one_finish_with_tokens_and_cost(tmp_path):
    async def go():
        script = [used(ai(search()), 1000, 100), used(ai(reply()), 2000, 50)]
        async with harness(tmp_path, script, settings_overrides=PRICES) as h:
            await h.run()
            assert finishes(h) == []  # awaiting approval: not finished
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            [fin] = finishes(h)
            assert fin["ticket_id"] == "TCK-9001" and fin["disposition"] == "resolved"
            assert (fin["tokens_in"], fin["tokens_out"]) == (3000, 150)
            assert fin["cost_usd"] == pytest.approx(3000 / 1e6 * 1.0 + 150 / 1e6 * 2.0)
            assert fin["agent_seconds"] >= 0 and fin["total_seconds"] >= fin["agent_seconds"]
            assert (await h.state())["metrics"]["tokens_in"] == 3000
            # a resume of the finished thread returns the stored outcome and adds no second event
            assert (await h.resume(await h.decide())).status == "resolved"
            assert len(finishes(h)) == 1
            summary = summarize_runs(h.events())
            assert summary["resolved"] == 1 and summary["cost_per_resolved"] == pytest.approx(fin["cost_usd"])
            [run] = recent_runs(h.events())
            assert [t["name"] for t in run["tool_trace"]] == ["search_kb", "send_reply"]

    asyncio.run(go())


def test_missing_usage_counts_as_zero_and_zero_prices_cost_nothing(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            await h.resume(await h.decide())
            [fin] = finishes(h)
            assert (fin["tokens_in"], fin["tokens_out"], fin["cost_usd"]) == (0, 0, 0.0)

    asyncio.run(go())


def test_agent_plain_reply_after_a_write_resolves_with_one_finish(tmp_path):
    async def go():
        script = [used(ai(tool_call("issue_refund", "w1", amount=40.0, reason="dup")), 10, 1),
                  used(ai(text="Refund issued."), 20, 2)]
        async with harness(tmp_path, script) as h:
            await h.run()
            assert finishes(h) == []
            assert (await h.resume(await h.decide())).status == "resolved"
            [fin] = finishes(h)
            assert fin["disposition"] == "resolved" and (fin["tokens_in"], fin["tokens_out"]) == (30, 3)

    asyncio.run(go())


def test_escalated_ticket_writes_one_finish(tmp_path):
    async def go():
        async with harness(tmp_path, [used(ai(text="I am not sure."), 500, 40)], settings_overrides=PRICES) as h:
            result = await h.run()
            assert result.status == "escalated"
            [fin] = finishes(h)
            assert fin["disposition"] == "escalated" and (fin["tokens_in"], fin["tokens_out"]) == (500, 40)
            assert fin["cost_usd"] == pytest.approx(500 / 1e6 + 80 / 1e6)
            assert h.events()[-1]["type"] == "ticket_finished"  # after the escalation and memory events

    asyncio.run(go())


def test_step_limit_escalation_writes_one_finish(tmp_path):
    async def go():
        script = [ai(tool_call("get_account", f"r{i}")) for i in range(12)]
        async with harness(tmp_path, script, settings_overrides={"step_limit": 6}) as h:
            result = await h.run()
            assert result.status == "escalated" and result.packet.reason == "step limit reached"
            assert [f["disposition"] for f in finishes(h)] == ["escalated"]
            await h.resume(await h.decide())  # stored outcome
            assert len(finishes(h)) == 1

    asyncio.run(go())


class RecallFails:
    def __init__(self, real):
        self.real = real

    def recall(self, customer_id):
        raise OSError("memory db locked")

    def save(self, *a, **kw):
        return self.real.save(*a, **kw)


def test_safety_net_escalation_writes_one_finish(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(text="unused")]) as h:
            _GRAPH_NODES[h.graph].memory = RecallFails(h.env.memory)
            result = await h.run()
            assert result.packet.reason == "internal error: OSError"
            assert [f["disposition"] for f in finishes(h)] == ["escalated"]
            await h.resume(await h.decide())
            assert len(finishes(h)) == 1

    asyncio.run(go())


def test_safety_net_on_resume_writes_one_finish(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()

            async def broken(*a, **kw):
                raise KeyError("boom")

            _GRAPH_NODES[h.graph]._run_write = broken
            assert (await h.resume(await h.decide())).status == "escalated"
            assert [f["disposition"] for f in finishes(h)] == ["escalated"]

    asyncio.run(go())


class Crash(BaseException):
    """A process dying mid-node: not an Exception, so nothing catches it."""


def test_crash_before_the_finish_is_recorded_once_on_the_next_resume(tmp_path):
    """The process dies in save_memory, after the status is final but before the finish is recorded. The next
    resume returns the stored outcome and records the finish; a further resume adds nothing."""

    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())], structured=[Crash("power cut")]) as h:
            await h.run()
            with pytest.raises(Crash):
                await h.resume(await h.decide())
            assert finishes(h) == []
            assert (await h.resume(await h.decide())).status == "resolved"
            assert [f["disposition"] for f in finishes(h)] == ["resolved"]
            assert (await h.resume(await h.decide())).status == "resolved"
            assert len(finishes(h)) == 1

    asyncio.run(go())


def test_record_finish_is_guarded_by_the_audit_log(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(text="I am not sure.")]) as h:
            await h.run()
            state = await h.state()
            nodes = _GRAPH_NODES[h.graph]
            assert record_finish(nodes.audit, state, h.settings, now=0.0) is False  # already recorded
            assert len(finishes(h)) == 1

    asyncio.run(go())


def test_total_time_includes_the_human_wait_and_agent_time_does_not(tmp_path):
    async def go():
        clock = FakeClock(step=1.0)
        async with harness(tmp_path, [ai(search()), ai(reply())], clock=clock) as h:
            await h.run()
            started = (await h.state())["started_at"]
            assert started == 1_000_000.0  # the first clock read is the ticket's start
            clock.now += 3600.0  # the reviewer takes an hour
            await h.resume(await h.decide())
            [fin] = finishes(h)
            node_seconds = (await h.state())["metrics"]["node_seconds"]
            # every completed node took exactly one tick; the interrupted first approval run is not counted
            assert node_seconds == {"recall_memory": 1.0, "agent": 2.0, "tools": 2.0, "approval": 1.0, "save_memory": 1.0}
            assert fin["agent_seconds"] == pytest.approx(7.0)
            assert fin["total_seconds"] >= 3600.0 + fin["agent_seconds"]
            assert fin["total_seconds"] == pytest.approx(clock.now - clock.step - started)

    asyncio.run(go())


def test_memory_extraction_tokens_are_counted_when_exposed(tmp_path):
    async def go():
        raw = used(AIMessage(content="{}"), 300, 30)
        structured = [{"raw": raw, "parsed": {"facts": [{"kind": "preference", "text": "Prefers email replies"}]},
                       "parsing_error": None}]
        async with harness(tmp_path, [used(ai(text="Not sure."), 100, 10)], structured=structured) as h:
            await h.run()
            [fin] = finishes(h)
            assert (fin["tokens_in"], fin["tokens_out"]) == (400, 40)
            assert h.env.memory.recall("CUST-1001") == ["preference: Prefers email replies"]

    asyncio.run(go())


def test_memory_parsing_error_still_counts_tokens_and_logs_the_failure(tmp_path):
    async def go():
        raw = used(AIMessage(content="not json"), 300, 30)
        structured = [{"raw": raw, "parsed": None, "parsing_error": ValueError("bad json")}]
        async with harness(tmp_path, [ai(text="Not sure.")], structured=structured) as h:
            await h.run()
            [fin] = finishes(h)
            assert (fin["tokens_in"], fin["tokens_out"]) == (300, 30)
            assert [e["error"] for e in events_of(h.events(), "memory_save_failed")] == ["ValueError"]
            assert h.env.memory.recall("CUST-1001") == []

    asyncio.run(go())


def test_plain_structured_result_without_usage_is_skipped_silently(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(text="Not sure.")], structured=[NO_FACTS]) as h:
            await h.run()
            [fin] = finishes(h)
            assert (fin["tokens_in"], fin["tokens_out"]) == (0, 0)
            assert not events_of(h.events(), "memory_save_failed")

    asyncio.run(go())
