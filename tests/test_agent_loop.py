import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from supportsage_agent.agent import AgentResult, Ticket, build_agent, make_chat_model, run_ticket
from supportsage_agent.guards import INJECTED
from tests.fakes import ScriptedChatModel, agent_env, ai, make_settings, tool_call

TICKET = Ticket(ticket_id="TCK-9001", customer_id="CUST-1001", text="I was charged twice this month. Can you help?")
THREAD = "thread-1"
NO_FACTS = {"facts": []}


class SleepRecorder:
    def __init__(self):
        self.sleeps: list[float] = []

    async def __call__(self, s: float) -> None:
        self.sleeps.append(s)


async def _run(tmp_path, script, *, batches=None, structured=None, ticket=TICKET, memories=(), sleep=None):
    async with agent_env(tmp_path, batches) as env:
        for customer_id, kind, text in memories:
            assert env.memory.save(customer_id, kind, text)
        model = ScriptedChatModel(script, [NO_FACTS] if structured is None else structured)
        kw = {"sleep": sleep} if sleep is not None else {}
        graph = build_agent(env.settings, model, env.tools, env.memory, env.control, env.audit, env.checkpointer, **kw)
        result = await run_ticket(graph, ticket, THREAD, env.settings)
        snapshot = await graph.aget_state({"configurable": {"thread_id": THREAD}})
        return SimpleNamespace(result=result, state=snapshot.values, model=model, env=env, events=env.audit.read())


def run(tmp_path, script, **kw):
    return asyncio.run(_run(tmp_path, script, **kw))


def tool_messages(state) -> list[ToolMessage]:
    return [m for m in state["messages"] if isinstance(m, ToolMessage)]


def tool_message_ids(state) -> list[str]:
    return [m.tool_call_id for m in tool_messages(state)]


def reply(call_id="w1", text="We have refunded the duplicate charge."):
    return tool_call("send_reply", call_id, text=text)


# ---- brief tests ----


def test_agent_searches_then_proposes_reply_and_pauses_for_approval(tmp_path):
    script = [ai(tool_call("search_kb", "s1", query="duplicate charge refund")), ai(reply())]
    out = run(tmp_path, script, batches=[[1.2, -0.5]])
    assert isinstance(out.result, AgentResult)
    assert out.result.status == "awaiting_approval"
    pending = out.result.pending
    assert pending["tool"] == "send_reply"
    assert pending["args"] == {"text": "We have refunded the duplicate charge."}
    assert pending["draft"] == "We have refunded the duplicate charge."
    assert pending["tier"] == 2
    assert pending["risk_reason"]
    # the card (Task 11 interrupt payload) omits the call id and key; the state keeps them for execution
    assert out.state["pending"]["call_id"] == "w1"
    key = out.state["pending"]["idempotency_key"]
    assert key and isinstance(key, str)
    assert out.state["search_count"] == 1
    assert out.state["best_rerank"] == 1.2
    assert out.state["evidence"] == [
        {"source_id": "kb-1-0", "rerank_score": 1.2},
        {"source_id": "kb-1-1", "rerank_score": -0.5},
    ]
    # nothing was sent
    assert not [e for e in out.events if e["type"] == "write_executed"]
    assert out.result.packet is None


def test_fourth_search_is_refused(tmp_path):
    script = [
        ai(tool_call("search_kb", "s1", query="q one")),
        ai(tool_call("search_kb", "s2", query="q two")),
        ai(tool_call("search_kb", "s3", query="q three")),
        ai(tool_call("search_kb", "s4", query="q four")),
        ai(reply()),
    ]
    out = run(tmp_path, script, batches=[[0.1], [0.2], [0.3], [0.4]])
    assert out.env.retriever.queries == ["q one", "q two", "q three"]
    assert out.state["search_count"] == 3
    refused = next(m for m in tool_messages(out.state) if m.tool_call_id == "s4")
    assert refused.status == "error"
    assert "limit" in refused.content and "send_reply" in refused.content
    last = out.state["tool_trace"][-1]
    assert last["name"] == "search_kb" and last["ok"] is False and last["error"] == "search_cap_reached"
    assert out.result.status == "awaiting_approval"


def test_failed_searches_count_toward_cap_and_fourth_is_refused(tmp_path):
    script = [ai(tool_call("search_kb", f"s{i}", query=f"q {i}")) for i in range(1, 5)] + [ai(text="unsure")]
    sleep = SleepRecorder()
    out = run(tmp_path, script, batches=[RuntimeError("index down")] * 9, sleep=sleep)
    # three executed searches, three attempts each; the fourth never reaches the retriever
    assert out.env.retriever.queries == ["q 1"] * 3 + ["q 2"] * 3 + ["q 3"] * 3
    assert out.state["search_count"] == 3
    assert out.state["best_rerank"] is None and out.state["evidence"] == []
    refused = next(m for m in tool_messages(out.state) if m.tool_call_id == "s4")
    assert refused.status == "error" and "limit" in refused.content
    assert out.state["tool_trace"][-1]["error"] == "search_cap_reached"


def test_three_searches_in_one_message_at_count_two_run_only_one(tmp_path):
    script = [
        ai(tool_call("search_kb", "s1", query="a")),
        ai(tool_call("search_kb", "s2", query="b")),
        ai(tool_call("search_kb", "s3", query="c"), tool_call("search_kb", "s4", query="d"),
           tool_call("search_kb", "s5", query="e")),
        ai(reply()),
    ]
    out = run(tmp_path, script, batches=[[0.1], [0.2], [0.3], [0.4], [0.5]])
    assert out.env.retriever.queries == ["a", "b", "c"]
    assert out.state["search_count"] == 3
    assert out.state["best_rerank"] == 0.3
    msgs = {m.tool_call_id: m for m in tool_messages(out.state)}
    assert msgs["s3"].status == "success"
    assert msgs["s4"].status == "error" and msgs["s5"].status == "error"
    assert [t["error"] for t in out.state["tool_trace"][-2:]] == ["search_cap_reached"] * 2


def test_invalid_search_does_not_count_toward_cap(tmp_path):
    script = [
        ai(tool_call("search_kb", "bad", wrong="x")),
        ai(tool_call("search_kb", "s1", query="a")),
        ai(tool_call("search_kb", "s2", query="b")),
        ai(tool_call("search_kb", "s3", query="c")),
        ai(reply()),
    ]
    out = run(tmp_path, script, batches=[[0.1], [0.2], [0.3]])
    assert out.env.retriever.queries == ["a", "b", "c"]
    assert out.state["search_count"] == 3 and out.state["invalid_calls"] == 1


def test_best_rerank_is_max_across_searches(tmp_path):
    script = [
        ai(tool_call("search_kb", "s1", query="first")),
        ai(tool_call("search_kb", "s2", query="second")),
        ai(tool_call("search_kb", "s3", query="third")),
        ai(reply()),
    ]
    out = run(tmp_path, script, batches=[[-5.0, -6.0], [2.5, float("nan")], [0.5, None]])
    assert out.state["best_rerank"] == 2.5
    assert out.state["search_count"] == 3
    assert out.result.status == "awaiting_approval"


def test_reply_proposal_with_weak_evidence_escalates_instead(tmp_path):
    script = [ai(tool_call("search_kb", "s1", query="obscure")), ai(reply(text="Maybe try restarting."))]
    out = run(tmp_path, script, batches=[[-4.2, -7.0]])
    assert out.result.status == "escalated"
    assert out.result.pending is None
    packet = out.result.packet
    assert packet.low_confidence is True
    assert "weak evidence" in packet.reason and "-4.2" in packet.reason and "-3.0" in packet.reason
    assert packet.recommendation == "LOW CONFIDENCE: Maybe try restarting."
    assert [e["source_id"] for e in packet.evidence] == ["kb-1-0", "kb-1-1"]
    # the refused reply still gets its ToolMessage
    assert tool_message_ids(out.state).count("w1") == 1


def test_reply_proposal_without_any_search_escalates(tmp_path):
    out = run(tmp_path, [ai(reply(text="Your refund is on the way."))])
    assert out.result.status == "escalated"
    assert out.result.packet.reason == "no evidence retrieved: no search was run before the reply"
    assert out.result.packet.low_confidence is True
    assert out.state["best_guess"] == "Your refund is on the way."


def test_recalled_memories_appear_in_prompt(tmp_path):
    memories = [
        ("CUST-1001", "preference", "Prefers email over phone"),
        ("CUST-1002", "preference", "Speaks only German"),
    ]
    out = run(tmp_path, [ai(tool_call("search_kb", "s1", query="q")), ai(reply())], batches=[[1.0]], memories=memories)
    system = out.model.calls[0][0]
    assert isinstance(system, SystemMessage)
    assert "Known about this customer" in system.content
    assert "preference: Prefers email over phone" in system.content
    assert "German" not in system.content
    assert out.state["memories"] == ["preference: Prefers email over phone"]


def test_no_memory_section_when_nothing_recalled(tmp_path):
    out = run(tmp_path, [ai(tool_call("search_kb", "s1", query="q")), ai(reply())], batches=[[1.0]])
    assert "Known about this customer" not in out.model.calls[0][0].content


def test_model_never_sees_customer_id_argument(tmp_path):
    out = run(tmp_path, [ai(tool_call("get_account", "r1")), ai(text="I cannot tell.")])
    specs = out.model.bound_tools[0]
    assert {s["function"]["name"] for s in specs} == {
        "search_kb", "get_account", "get_ticket_history", "send_reply", "create_ticket", "issue_refund"
    }
    for spec in specs:
        params = spec["function"]["parameters"]
        assert not INJECTED & set(params.get("properties", {}))
        assert not INJECTED & set(params.get("required", []))
    # the prompt and the ticket message carry no ids
    first = out.model.calls[0]
    for msg in first:
        assert "TCK-9001" not in msg.content and "CUST-1001" not in msg.content
    # but the read itself ran for the ticket's customer
    assert out.state["account"]["customer_id"] == "CUST-1001"


def test_agent_finishing_without_write_escalates_with_best_guess(tmp_path):
    script = [ai(tool_call("search_kb", "s1", query="q")), ai(text="It might be a billing sync delay.")]
    out = run(tmp_path, script, batches=[[1.0]])
    assert out.result.status == "escalated"
    packet = out.result.packet
    assert packet.reason == "agent could not answer from the retrieved passages"
    assert packet.low_confidence is True
    assert packet.recommendation == "LOW CONFIDENCE: It might be a billing sync delay."
    assert packet.ticket_id == "TCK-9001"
    assert packet.customer["customer_id"] == "CUST-1001"
    assert [t["name"] for t in packet.tool_trace] == ["search_kb"]


# ---- added tests ----


def test_injected_ids_override_model_supplied_ids(tmp_path):
    script = [ai(tool_call("get_account", "r1", customer_id="CUST-1002")), ai(text="done")]
    out = run(tmp_path, script)
    assert out.state["account"]["customer_id"] == "CUST-1001"
    trace = out.state["tool_trace"][0]
    assert trace["args"] == {"customer_id": "CUST-1001"}


def test_every_tool_call_gets_one_tool_message_with_two_writes(tmp_path):
    script = [
        ai(tool_call("search_kb", "s1", query="q")),
        ai(reply("w1"), tool_call("create_ticket", "w2", summary="Follow up", priority="low")),
    ]
    out = run(tmp_path, script, batches=[[1.0]])
    assert out.result.status == "awaiting_approval"
    assert out.state["pending"]["call_id"] == "w1"
    ids = tool_message_ids(out.state)
    assert ids.count("s1") == 1 and ids.count("w2") == 1
    # the pending write gets its ToolMessage when it is approved or rejected (Task 11)
    assert ids.count("w1") == 0
    skipped = next(m for m in tool_messages(out.state) if m.tool_call_id == "w2")
    assert skipped.content.startswith("Not run")


def test_read_and_write_in_one_message_runs_read_first(tmp_path):
    script = [ai(tool_call("issue_refund", "w1", amount=49.0, reason="duplicate charge"), tool_call("get_account", "r1"))]
    out = run(tmp_path, script)
    assert out.result.status == "awaiting_approval"
    pending = out.result.pending
    assert pending["tool"] == "issue_refund" and pending["tier"] == 3
    assert pending["args"] == {"amount": 49.0, "reason": "duplicate charge"}
    assert "49" in pending["draft"] and pending["risk_reason"]
    assert out.state["account"]["customer_id"] == "CUST-1001"
    assert tool_message_ids(out.state) == ["r1"]


def test_create_ticket_and_refund_are_not_rerank_gated(tmp_path):
    out = run(tmp_path, [ai(tool_call("create_ticket", "w1", summary="Investigate SSO", priority="high"))])
    assert out.result.status == "awaiting_approval"
    assert out.result.pending["tool"] == "create_ticket"


def test_invalid_call_gets_error_message_and_nothing_executes(tmp_path):
    script = [
        ai(tool_call("search_kb", "bad1", wrong="x"), tool_call("delete_everything", "bad2")),
        ai(text="no idea"),
    ]
    out = run(tmp_path, script)
    assert out.env.retriever.queries == []
    assert out.state["invalid_calls"] == 2
    msgs = {m.tool_call_id: m for m in tool_messages(out.state)}
    assert msgs["bad1"].status == "error" and "unknown argument" in msgs["bad1"].content
    assert msgs["bad2"].status == "error" and "unknown tool" in msgs["bad2"].content
    assert not [e for e in out.events if e["type"] == "tool_call"]


def test_failed_read_after_retries_is_recorded_and_returned_as_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")
    sleep = SleepRecorder()
    out = run(tmp_path, [ai(tool_call("get_account", "r1")), ai(text="cannot check the account")], sleep=sleep)
    assert sleep.sleeps == [1.0, 2.0]
    assert out.state["failure"] == {"tool": "get_account", "error": "simulated_failure"}
    msg = tool_messages(out.state)[0]
    assert msg.status == "error" and "simulated_failure" in msg.content
    assert out.state["tool_trace"][0] == {
        "name": "get_account", "args": {"customer_id": "CUST-1001"}, "ok": False, "error": "simulated_failure", "attempts": 3
    }
    assert out.state["account"] is None
    assert any("get_account failed after retries" in u for u in out.result.packet.unresolved)


def test_audit_events_are_written(tmp_path):
    script = [ai(tool_call("search_kb", "s1", query="q")), ai(text="unsure")]
    out = run(tmp_path, script, batches=[[1.0]])
    types = [e["type"] for e in out.events]
    assert types[0] == "ticket_started"
    assert out.events[0]["ticket_id"] == "TCK-9001" and out.events[0]["customer_id"] == "CUST-1001"
    call = next(e for e in out.events if e["type"] == "tool_call")
    assert call["name"] == "search_kb" and call["ok"] is True and call["attempts"] == 1
    esc = next(e for e in out.events if e["type"] == "escalation")
    assert esc["reason"] == "agent could not answer from the retrieved passages" and esc["low_confidence"] is True


def test_memory_facts_saved_at_end_of_escalated_ticket(tmp_path):
    facts = {
        "facts": [
            {"kind": "preference", "text": "Prefers email replies"},
            {"kind": "bogus", "text": "should be rejected"},
            {"kind": "preference", "text": "x" * 300},
            {"kind": "escalation_outcome", "text": "agent guessed"},
            {"kind": "refund_issued", "text": "49.00 on 2026-11-30"},
        ]
    }
    out = run(tmp_path, [ai(text="unsure")], structured=[facts])
    assert out.env.memory.recall("CUST-1001") == ["preference: Prefers email replies"]
    assert out.env.memory.recall("CUST-1002") == []
    assert not [e for e in out.events if e["type"] == "memory_save_failed"]


def test_memory_save_failure_does_not_break_ticket(tmp_path):
    out = run(tmp_path, [ai(text="unsure")], structured=[RuntimeError("model down")])
    assert out.result.status == "escalated"
    failed = [e for e in out.events if e["type"] == "memory_save_failed"]
    assert len(failed) == 1 and failed[0]["error"] == "RuntimeError"


def test_no_memory_save_when_awaiting_approval(tmp_path):
    out = run(tmp_path, [ai(tool_call("search_kb", "s1", query="q")), ai(reply())], batches=[[1.0]], structured=[])
    assert out.model.structured_calls == []


@pytest.mark.parametrize("field", ["ticket_id", "customer_id"])
@pytest.mark.parametrize("value", ["", "   "])
def test_blank_ids_raise_value_error(tmp_path, field, value):
    bad = TICKET.model_copy(update={field: value})
    with pytest.raises(ValueError):
        run(tmp_path, [ai(text="x")], ticket=bad)


def test_run_ticket_messages_start_with_ticket_text(tmp_path):
    out = run(tmp_path, [ai(text="unsure")])
    first = out.result.messages[0]
    assert isinstance(first, HumanMessage) and TICKET.text in first.content
    assert isinstance(out.result.messages[-1], AIMessage)


@pytest.mark.live
def test_live_model_drives_the_graph(tmp_path):
    """Real Nebius chat model, stub retrieval: the run must end awaiting approval or escalated."""
    from dataclasses import replace

    from supportsage_agent.config import Settings

    real = Settings()
    if real.missing():
        pytest.skip("live settings not configured")

    async def go():
        async with agent_env(tmp_path, batches=[[2.0, 1.0]] * 3) as env:
            settings = replace(real, audit_path=env.settings.audit_path)
            model = make_chat_model(settings)
            graph = build_agent(settings, model, env.tools, env.memory, env.control, env.audit, env.checkpointer)
            return await run_ticket(graph, TICKET, THREAD, settings), env.audit.read()

    result, events = asyncio.run(go())
    assert result.status in {"awaiting_approval", "escalated"}
    assert events[0]["type"] == "ticket_started"


def test_make_chat_model_settings_and_key_not_exposed(tmp_path):
    from dataclasses import replace

    settings = replace(make_settings(tmp_path), api_key="sk-test-not-real-123", chat_model="some/model")
    model = make_chat_model(settings)
    assert model.model_name == "some/model"
    assert model.temperature == 0
    assert model.max_retries == 0
    assert model.request_timeout == settings.timeout_chat_s
    assert model.openai_api_base == settings.base_url
    assert "sk-test-not-real-123" not in repr(model)
    assert "sk-test-not-real-123" not in json.dumps(model.model_dump(), default=str)
