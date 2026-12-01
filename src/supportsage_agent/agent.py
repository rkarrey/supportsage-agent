"""The SupportSage agent graph (spec section 5): recall_memory -> agent <-> tools -> approval | escalate -> save_memory.

Public entry points: `Ticket`, `AgentResult`, `make_chat_model`, `build_agent`, `run_ticket`.
The nodes and the graph state live in `agent_nodes.py`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Literal

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict

from .agent_nodes import AgentNodes, AgentState
from .agent_prompts import TICKET_TEMPLATE
from .audit import AuditLog
from .handoff import HandoffPacket

__all__ = ["AgentResult", "AgentState", "Ticket", "build_agent", "make_chat_model", "run_ticket"]


class Ticket(BaseModel):
    ticket_id: str
    customer_id: str
    text: str


class AgentResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["awaiting_approval", "resolved", "escalated"]
    pending: dict | None = None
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
    g.add_conditional_edges("agent", n.route_after_agent, ["tools", "escalate"])
    g.add_conditional_edges("tools", n.route_after_tools, ["agent", "approval", "escalate"])
    g.add_edge("approval", END)
    g.add_edge("escalate", "save_memory")
    g.add_edge("save_memory", END)
    return g.compile(checkpointer=checkpointer)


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


def to_result(state: dict) -> AgentResult:
    packet = state.get("packet")
    return AgentResult(
        status=state["status"],
        pending=state.get("pending") if state["status"] == "awaiting_approval" else None,
        packet=HandoffPacket(**packet) if packet else None,
        messages=list(state.get("messages") or []),
    )


async def run_ticket(graph, ticket: Ticket, thread_id: str, settings) -> AgentResult:
    """Run one ticket until it pauses for approval or ends. Blank ids are rejected before anything runs."""
    for field in ("ticket_id", "customer_id"):
        if not getattr(ticket, field).strip():
            raise ValueError(f"ticket {field} must not be blank")
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ValueError("thread_id must not be blank")
    AuditLog(settings.audit_path).append("ticket_started", ticket.ticket_id, customer_id=ticket.customer_id)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.step_limit}
    final = await graph.ainvoke(initial_state(ticket), config)
    return to_result(final)
