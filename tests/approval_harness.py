"""Shared harness for the approval tests (Task 11): scripted model, stub retriever, in-process tools."""

from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from supportsage_agent.agent import Decision, Ticket, build_agent, resume_ticket, run_ticket
from supportsage_agent.toolbox import ToolBox
from tests.fakes import ScriptedChatModel, agent_env, tool_call

TICKET = Ticket(ticket_id="TCK-9001", customer_id="CUST-1001", text="I was charged twice this month. Can you help?")
THREAD = "thread-approval"
NO_FACTS = {"facts": []}
PAYLOAD_KEYS = {"tool", "args", "draft", "sources", "risk_reason", "tier", "approval_id"}



class SleepRecorder:
    def __init__(self):
        self.sleeps: list[float] = []

    async def __call__(self, s: float) -> None:
        self.sleeps.append(s)


def search(call_id="s1", query="duplicate charge refund"):
    return tool_call("search_kb", call_id, query=query)


def reply(call_id="w1", text="We have refunded the duplicate charge."):
    return tool_call("send_reply", call_id, text=text)


@asynccontextmanager
async def harness(
    tmp_path, script, *, batches=([1.5, -0.5],), structured=None, checkpointer=None, sleep=None, ticket=TICKET,
    toolbox_cls=ToolBox, settings_overrides=None, clock=None, build_kwargs=None,
):
    batches = [b if isinstance(b, BaseException) else list(b) for b in batches]  # an exception batch is raised
    async with agent_env(tmp_path, batches, toolbox_cls=toolbox_cls) as env:
        settings = replace(env.settings, **(settings_overrides or {}))
        model = ScriptedChatModel(script, [NO_FACTS] * 3 if structured is None else structured)
        extra = {"clock": clock} if clock is not None else {}  # the default clock otherwise (existing call sites)
        extra.update(build_kwargs or {})
        graph = build_agent(
            settings, model, env.tools, env.memory, env.control, env.audit,
            checkpointer if checkpointer is not None else env.checkpointer, sleep=sleep or SleepRecorder(), **extra,
        )
        config = {"configurable": {"thread_id": THREAD}}

        async def state():
            return (await graph.aget_state(config)).values

        async def interrupts():
            return (await graph.aget_state(config)).interrupts

        last_card = {"id": None}

        async def decide(action="approve", edited_args=None, feedback=""):
            """A decision bound to the card now awaiting approval (or the last card seen, once none is pending)."""
            pending = await interrupts()
            if pending:
                last_card["id"] = pending[0].value["approval_id"]
            return Decision(action=action, edited_args=edited_args, feedback=feedback, approval_id=last_card["id"] or "none")

        yield SimpleNamespace(
            env=env,
            graph=graph,
            model=model,
            run=lambda: run_ticket(graph, ticket, THREAD, settings),
            resume=lambda d: resume_ticket(graph, THREAD, d, settings),
            settings=settings,
            state=state,
            interrupts=interrupts,
            decide=decide,
            events=lambda: env.audit.read(),
        )


def events_of(events, kind):
    return [e for e in events if e["type"] == kind]


def assert_messages_valid(state):
    """Every tool call has exactly one ToolMessage, and every ToolMessage answers a tool call."""
    call_ids = [c["id"] for m in state["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
    answered = [m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)]
    assert sorted(call_ids) == sorted(answered)
    assert len(set(call_ids)) == len(call_ids)


def tool_message(state, call_id) -> ToolMessage:
    found = [m for m in state["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == call_id]
    assert len(found) == 1
    return found[0]
