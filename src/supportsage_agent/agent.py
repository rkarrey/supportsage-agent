"""The SupportSage agent graph (spec section 5): recall_memory -> agent <-> tools -> approval | escalate -> save_memory.

Public entry points: `Ticket`, `AgentResult`, `Decision`, `make_chat_model`, `build_agent`, `run_ticket`,
`resume_ticket`. The nodes and the graph state live in `agent_nodes.py`; the decision model and the approval
card payload live in `approval.py`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Literal
from weakref import WeakKeyDictionary

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from .agent_nodes import AgentNodes, AgentState
from .agent_prompts import TICKET_TEMPLATE
from .approval import Decision, decision_error
from .audit import AuditLog
from .handoff import HandoffPacket

__all__ = [
    "AgentResult", "AgentState", "Decision", "Ticket", "build_agent", "make_chat_model", "resume_ticket", "run_ticket"
]

# The nodes (with their tools and audit log) of every graph built by build_agent, so run_ticket and
# resume_ticket use the same AuditLog and tool schemas the graph was built with.
_GRAPH_NODES: WeakKeyDictionary = WeakKeyDictionary()


class Ticket(BaseModel):
    ticket_id: str
    customer_id: str
    text: str


class AgentResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["awaiting_approval", "resolved", "escalated"]
    pending: dict | None = None  # the approval card: {tool, args, draft, sources, risk_reason, tier}
    packet: HandoffPacket | None = None
    messages: list = []


def make_chat_model(settings) -> ChatOpenAI:
    """The Nebius chat model (OpenAI-compatible). The key is held as a SecretStr and never logged."""
    return ChatOpenAI(
        model=settings.chat_model,
        base_url=settings.base_url,
        api_key=settings.api_key,
        timeout=settings.timeout_chat_s,
        max_retries=0,
        temperature=0,
    )


def build_agent(
    settings,
    model,
    tools,
    memory,
    control,
    audit: AuditLog,
    checkpointer,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> CompiledStateGraph:
    """Compile the agent graph. `sleep` is the retry backoff hook (tests pass a fake)."""
    n = AgentNodes(settings, model, tools, memory, control, audit, sleep)
    g = StateGraph(AgentState)
    g.add_node("recall_memory", n.recall_memory)
    g.add_node("agent", n.agent)
    g.add_node("tools", n.tools_node)
    g.add_node("approval", n.approval)
    g.add_node("escalate", n.escalate)
    g.add_node("save_memory", n.save_memory)
    g.add_edge(START, "recall_memory")
    g.add_edge("recall_memory", "agent")
    g.add_conditional_edges("agent", n.route_after_agent, ["tools", "escalate", "save_memory"])
    g.add_conditional_edges("tools", n.route_after_tools, ["agent", "approval", "escalate"])
    g.add_conditional_edges("approval", n.route_after_approval, ["agent", "save_memory"])
    g.add_edge("escalate", "save_memory")
    g.add_edge("save_memory", END)
    graph = g.compile(checkpointer=checkpointer)
    _GRAPH_NODES[graph] = n
    return graph


def initial_state(ticket: Ticket) -> AgentState:
    return {
        "messages": [HumanMessage(TICKET_TEMPLATE.format(text=ticket.text))],
        "ticket": ticket.model_dump(),
        "memories": [],
        "search_count": 0,
        "best_rerank": None,
        "evidence": [],
        "tool_trace": [],
        "account": None,
        "pending": None,
        "executed_writes": [],
        "escalation": None,
        "invalid_calls": 0,
        "failure": None,
        "blocked_writes": [],
        "best_guess": None,
        "status": "running",
        "packet": None,
    }


def to_result(state: dict, pending: dict | None = None) -> AgentResult:
    packet = state.get("packet")
    return AgentResult(
        status=state["status"],
        pending=pending,
        packet=HandoffPacket(**packet) if packet else None,
        messages=list(state.get("messages") or []),
    )


def _nodes(graph) -> AgentNodes:
    try:
        return _GRAPH_NODES[graph]
    except (KeyError, TypeError):
        raise ValueError("graph was not built by build_agent") from None


def _config(thread_id: str, settings) -> dict:
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must not be blank")
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.step_limit}


async def _outcome(graph, config: dict, final) -> AgentResult:
    """Map the end of an invocation to a result: a paused graph is `awaiting_approval` with the card as `pending`."""
    snapshot = await graph.aget_state(config)
    interrupts = (final.get("__interrupt__") if isinstance(final, dict) else None) or snapshot.interrupts
    if interrupts:
        return AgentResult(
            status="awaiting_approval", pending=dict(interrupts[0].value), messages=list(snapshot.values.get("messages") or [])
        )
    return to_result(snapshot.values)


async def run_ticket(graph, ticket: Ticket, thread_id: str, settings) -> AgentResult:
    """Run one new ticket until it pauses for approval or ends. Blank ids and existing threads are rejected
    before anything runs (re-running a paused thread would discard its stored proposal)."""
    for field in ("ticket_id", "customer_id"):
        if not getattr(ticket, field).strip():
            raise ValueError(f"ticket {field} must not be blank")
    config = _config(thread_id, settings)
    nodes = _nodes(graph)
    if (await graph.aget_state(config)).values:
        raise ValueError(f"thread already exists: {thread_id!r}; use resume_ticket to continue it")
    nodes.audit.append("ticket_started", ticket.ticket_id, customer_id=ticket.customer_id)
    final = await graph.ainvoke(initial_state(ticket), config)
    return await _outcome(graph, config, final)


async def resume_ticket(graph, thread_id: str, decision: Decision, settings) -> AgentResult:
    """Apply the human decision to a thread paused for approval.

    A thread that is no longer paused returns its stored outcome and executes nothing, so a second resume never
    runs the write again. An invalid decision raises ValueError before the graph is resumed, leaving the thread
    awaiting approval.
    """
    config = _config(thread_id, settings)
    nodes = _nodes(graph)
    decision = decision if isinstance(decision, Decision) else Decision.model_validate(decision)
    snapshot = await graph.aget_state(config)
    if not snapshot.values:
        raise ValueError(f"unknown thread: {thread_id!r}")
    if not snapshot.interrupts:
        if snapshot.values.get("status") not in ("resolved", "escalated"):
            raise ValueError(f"thread {thread_id!r} is not awaiting approval and has no final outcome")
        return to_result(snapshot.values)
    error = decision_error(snapshot.values["pending"], decision, nodes.tools)
    if error:
        raise ValueError(f"invalid approval decision: {error}")
    final = await graph.ainvoke(Command(resume=decision.model_dump()), config)
    return await _outcome(graph, config, final)
