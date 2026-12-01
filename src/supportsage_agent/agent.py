"""The SupportSage agent graph (spec section 5): recall_memory -> agent <-> tools -> approval | escalate -> save_memory.

Public entry points: `Ticket`, `AgentResult`, `Decision`, `make_chat_model`, `build_agent`, `run_ticket`,
`resume_ticket`, `record_reviewer_outcome`. The nodes live in `agent_nodes.py`, the graph state and pure helpers
in `agent_state.py`, the failure, control and escalation rules in `escalation.py`, and the decision model and
the approval card payload in `approval.py`.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal
from weakref import WeakKeyDictionary

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from .agent_nodes import AgentNodes, AgentState
from .agent_prompts import TICKET_TEMPLATE
from .approval import Decision, decision_error
from .audit import AuditLog
from .escalation import STEP_LIMIT_REASON, pause_refusal, record_reviewer_outcome, write_executed_event
from .handoff import HandoffPacket
from .metering import FINAL_STATUSES, empty_metrics, metered, record_finish

__all__ = [
    "AgentResult", "AgentState", "Decision", "Ticket", "build_agent", "escalate_stalled", "make_chat_model",
    "record_reviewer_outcome", "resume_ticket", "run_ticket",
]

_LOG = logging.getLogger(__name__)
_FINISH_STEPS = 10  # supersteps allowed to finish a thread after the step limit (escalate, save_memory)

# The nodes (with their tools and audit log) of every graph built by build_agent, so run_ticket and
# resume_ticket use the same AuditLog and tool schemas the graph was built with.
_GRAPH_NODES: WeakKeyDictionary = WeakKeyDictionary()
# Per graph, per thread: [asyncio.Lock, number of holders and waiters]. An entry is dropped when nobody uses it,
# so the map does not grow with the number of threads. In-process only (see docs/decision-log.md).
_THREAD_LOCKS: WeakKeyDictionary = WeakKeyDictionary()


class Ticket(BaseModel):
    ticket_id: str
    customer_id: str
    text: str


class AgentResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["awaiting_approval", "resolved", "escalated"]
    pending: dict | None = None  # the approval card: {tool, args, draft, sources, risk_reason, tier, approval_id, error?}
    packet: HandoffPacket | None = None
    messages: list = []
    ticket_id: str | None = None  # set by AgentService (the UI needs it for a generated id); None from run_ticket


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
    clock: Callable[[], float] = time.time,
    today: Callable[[], date] | None = None,
) -> CompiledStateGraph:
    """Compile the agent graph. `sleep` is the retry backoff hook (tests pass a fake). `clock` returns epoch
    seconds for a ticket's start and finish (total time); node durations use `time.perf_counter` with the default
    clock, and the injected clock otherwise, so a test controls both. `today` returns the date stated in the system
    prompt on each agent turn (default: the real UTC date)."""
    n = AgentNodes(settings, model, tools, memory, control, audit, sleep)
    n.clock = clock
    if today is not None:
        n.today = today
    timer = time.perf_counter if clock is time.time else clock
    g = StateGraph(AgentState)
    for name, node in (
        ("recall_memory", n.recall_memory), ("agent", n.agent), ("tools", n.tools_node), ("approval", n.approval),
        ("error_fallback", n.error_fallback), ("escalate", n.escalate), ("save_memory", n.save_memory),
    ):
        g.add_node(name, metered(name, node, timer))  # R16: per-node durations in state["metrics"]
    g.add_edge(START, "recall_memory")
    g.add_conditional_edges("recall_memory", n.route_after_recall, ["agent", "escalate"])
    g.add_conditional_edges("agent", n.route_after_agent, ["agent", "tools", "error_fallback", "escalate", "save_memory"])
    g.add_conditional_edges("tools", n.route_after_tools, ["agent", "approval", "error_fallback", "escalate"])
    g.add_conditional_edges("approval", n.route_after_approval, ["approval", "agent", "error_fallback", "save_memory"])
    g.add_edge("error_fallback", "escalate")
    g.add_edge("escalate", "save_memory")
    g.add_edge("save_memory", END)
    graph = g.compile(checkpointer=checkpointer)
    _GRAPH_NODES[graph] = n
    return graph


def initial_state(ticket: Ticket, started_at: float | None = None) -> AgentState:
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
        "approval_error": None,
        "executed_writes": [],
        "escalation": None,
        "invalid_calls": 0,
        "failure": None,
        "fallback": None,
        "blocked_writes": [],
        "unresolved_notes": [],
        "best_guess": None,
        "status": "running",
        "packet": None,
        "metrics": empty_metrics(),
        "started_at": started_at,
        "plain_nudges": 0,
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


@asynccontextmanager
async def _thread_lock(graph, thread_id: str) -> AsyncIterator[None]:
    """Serialize run_ticket/resume_ticket calls on one thread of one graph."""
    locks = _THREAD_LOCKS.setdefault(graph, {})
    entry = locks.setdefault(thread_id, [asyncio.Lock(), 0])
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if entry[1] == 0 and locks.get(thread_id) is entry:
            del locks[thread_id]


async def _outcome(graph, config: dict, final) -> AgentResult:
    """Map the end of an invocation to a result: a paused graph is `awaiting_approval` with the card as `pending`."""
    snapshot = await graph.aget_state(config)
    interrupts = (final.get("__interrupt__") if isinstance(final, dict) else None) or snapshot.interrupts
    if interrupts:
        return AgentResult(
            status="awaiting_approval", pending=dict(interrupts[0].value), messages=list(snapshot.values.get("messages") or [])
        )
    return to_result(snapshot.values)


async def _invoke(graph, value, config: dict, audit: AuditLog) -> AgentResult:
    """Run the graph. Hitting the step limit, or any unexpected exception inside a node, escalates from the last
    checkpoint instead of raising, so no thread is left stuck `running`. Cancellation and other BaseExceptions (a
    process dying) still propagate: the checkpoint then keeps the interrupt or step for recovery. So does an
    exception in `approval` after the pending write executed (round 2): the card stays resumable."""
    try:
        final = await graph.ainvoke(value, config)
    except GraphRecursionError:
        return await _finish_after_error(graph, config, STEP_LIMIT_REASON)
    except Exception as exc:  # noqa: BLE001 - the safety net; only the exception type is recorded
        snapshot = await graph.aget_state(config)
        if not snapshot.values:
            raise  # nothing was checkpointed: there is no thread to escalate
        pending = snapshot.values.get("pending") or {}
        if "approval" in snapshot.next and write_executed_event(audit, pending.get("idempotency_key")):
            # The decided write already ran but the node's updates were lost. Escalating here would hide it (no
            # executed_writes, no refund fact); re-raise and keep the card, so the crash-replay path (the same
            # decision again) completes the ticket with exactly that one execution.
            raise
        ticket_id = (snapshot.values.get("ticket") or {}).get("ticket_id", "unknown")
        audit.append("internal_error", ticket_id, error=type(exc).__name__, node=list(snapshot.next))
        try:
            return await _finish_after_error(graph, config, f"internal error: {type(exc).__name__}")
        except Exception:  # noqa: BLE001 - the escalation itself failed: surface the original error
            raise exc from None
    return await _outcome(graph, config, final)


# Nodes before which no escalation is under way yet: a step-limit (or internal-error) escalation is written only
# when the thread would next run one of these. Before error_fallback, escalate or save_memory the real escalation
# is already decided and is kept (its reason, low_confidence, failure event and write outcome).
_OPEN_NODES = frozenset({"recall_memory", "agent", "tools", "approval"})


async def _finish_after_error(graph, config: dict, reason: str) -> AgentResult:
    """End a thread whose run stopped early. If no escalation is under way, write one into the thread as if
    `error_fallback` had produced it; then run the remaining nodes (the real `escalate`, which logs the one
    `escalation` event, and `save_memory`) with a small separate step budget. The thread ends in a final state, so
    a later resume returns the stored outcome. For an internal error the failing node is the next one; if that is
    `error_fallback` it is replaced too, since running it again would fail again."""
    snapshot = await graph.aget_state(config)
    overridable = _OPEN_NODES if reason == STEP_LIMIT_REASON else _OPEN_NODES | {"error_fallback"}
    if set(snapshot.next) & overridable:
        update = {"escalation": {"reason": reason, "low_confidence": False}, "pending": None}
        await graph.aupdate_state(config, update, as_node="error_fallback")
    finish = {**config, "recursion_limit": _FINISH_STEPS}
    if (await graph.aget_state(finish)).next:
        await graph.ainvoke(None, finish)
    return await _outcome(graph, config, None)


async def _record_finish(graph, config: dict, nodes: AgentNodes) -> None:
    """R16: write the ticket's one `ticket_finished` event once its thread reached a final status (guarded by the
    audit log, so a replay or a later resume adds nothing). Best effort: a failure here never fails the ticket,
    and the next resume of the thread records it."""
    try:
        values = (await graph.aget_state(config)).values
        if values.get("status") in FINAL_STATUSES:
            record_finish(nodes.audit, values, nodes.settings, nodes.clock())
    except Exception as exc:  # noqa: BLE001 - metering never fails a ticket
        _LOG.warning("ticket_finished not recorded: %s", type(exc).__name__)


async def escalate_stalled(graph, thread_id: str, settings, reason: str) -> AgentResult | None:
    """Finish a thread whose run stopped without reaching an approval card or a final status (its task was
    cancelled or timed out): escalate it from its last checkpoint with `reason` through the same path as the step
    limit (one `escalation` event, a packet, status escalated) and record its `ticket_finished` event. An escalation
    already under way (next node error_fallback, escalate or save_memory) is kept and just completed. Returns None,
    touching nothing, for an unknown thread, a thread paused at an approval card, or one with nothing left to run.
    The caller must make sure no run of this thread is in flight."""
    config = _config(thread_id, settings)
    nodes = _nodes(graph)
    async with _thread_lock(graph, thread_id):
        snapshot = await graph.aget_state(config)
        if not snapshot.values or snapshot.interrupts or not snapshot.next:
            return None
        result = await _finish_after_error(graph, config, reason)
        await _record_finish(graph, config, nodes)
        return result


async def run_ticket(graph, ticket: Ticket, thread_id: str, settings) -> AgentResult:
    """Run one new ticket until it pauses for approval or ends. Blank ids and existing threads are rejected
    before anything runs (re-running a paused thread would discard its stored proposal)."""
    for field in ("ticket_id", "customer_id"):
        if not getattr(ticket, field).strip():
            raise ValueError(f"ticket {field} must not be blank")
    config = _config(thread_id, settings)
    nodes = _nodes(graph)
    async with _thread_lock(graph, thread_id):
        if (await graph.aget_state(config)).values:
            raise ValueError(f"thread already exists: {thread_id!r}; use resume_ticket to continue it")
        started_at = nodes.clock()
        nodes.audit.append("ticket_started", ticket.ticket_id, customer_id=ticket.customer_id)
        result = await _invoke(graph, initial_state(ticket, started_at), config, nodes.audit)
        await _record_finish(graph, config, nodes)
        return result


async def resume_ticket(graph, thread_id: str, decision: Decision, settings) -> AgentResult:
    """Apply the human decision to a thread paused for approval.

    Calls on one thread run one after another; the checkpoint is read and the decision checked under that lock.
    A thread that is no longer paused returns its stored outcome and executes nothing, so a second resume never
    runs the write again. An invalid decision raises ValueError before the graph is resumed, leaving the thread
    awaiting approval.

    Crash recovery: if the process died inside the approval node, the checkpoint still holds the interrupt (the
    decision was never committed), so the reviewer resumes again. The same decision completes the ticket with
    the one execution already recorded. A different edit is refused by the ToolBox (`idempotency_key_conflict`),
    and a reject is refused here when the proposed write's key already executed.

    R15: while the supervisor pause is on, approve and edit raise ValueError and the card stays pending; reject
    is still allowed.
    """
    config = _config(thread_id, settings)
    nodes = _nodes(graph)
    decision = decision if isinstance(decision, Decision) else Decision.model_validate(decision)
    async with _thread_lock(graph, thread_id):
        snapshot = await graph.aget_state(config)
        if not snapshot.values:
            raise ValueError(f"unknown thread: {thread_id!r}")
        if not snapshot.interrupts:
            if snapshot.values.get("status") not in ("resolved", "escalated"):
                raise ValueError(f"thread {thread_id!r} is not awaiting approval and has no final outcome")
            await _record_finish(graph, config, nodes)  # recovers a finish lost to a crash; never a second one
            return to_result(snapshot.values)
        pending = snapshot.values["pending"]
        error = decision_error(pending, decision, nodes.tools)
        if error:
            raise ValueError(f"invalid approval decision: {error}")
        if decision.action == "reject" and write_executed_event(nodes.audit, pending["idempotency_key"]):
            raise ValueError(
                "the proposed write already executed before an interruption; it cannot be rejected now. "
                "Resume with the decision that was applied (approve, or the same edit)."
            )
        # R15: approve and edit wait while the supervisor pause is on (flag read fresh, fail closed); a crash
        # replay of a write that already executed is allowed, since it executes nothing.
        refusal = pause_refusal(decision.action, nodes.control, nodes.audit, pending["idempotency_key"])
        if refusal:
            raise ValueError(f"invalid approval decision: {refusal}")
        result = await _invoke(graph, Command(resume=decision.model_dump()), config, nodes.audit)
        await _record_finish(graph, config, nodes)
        return result
