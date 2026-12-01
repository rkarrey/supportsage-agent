"""AgentService (ruling R17): a synchronous facade over the agent graph for the Streamlit pages.

The service runs on a `LoopRuntime` (service_runtime.py): one background thread with an asyncio loop, whose owner
task opens, for the service's lifetime, the six tools (the MCP server child process by default), the SQLite
checkpointer, the customer memory, the control flags, the audit log, the chat model and the compiled graph.

Every public method submits a coroutine to that loop and blocks with a bounded timeout, so the service can be used
from any number of Streamlit script threads: all graph and checkpointer work happens on the one loop thread, and
the per-thread lock in `agent.py` serializes runs and decisions on one ticket.

Thread ids equal ticket ids. The audit log's `ticket_started` events are the index of tickets the service knows
about (`list_pending`, `reconcile_finishes`); the checkpoint of each thread is the source of truth for its state.
A run that stops without reaching an approval card or a final status (its call timed out, or `close()` cancelled
it) is escalated as an interrupted run: at once after a timeout, otherwise by `reconcile_finishes` at the next start.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import AsyncExitStack, contextmanager
from datetime import datetime
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from . import service_audit as audit_index
from .agent import (
    AgentResult, Decision, Ticket, build_agent, escalate_stalled, make_chat_model, record_reviewer_outcome,
    resume_ticket, run_ticket, to_result,
)
from .audit import AuditLog
from .config import get_settings
from .control import control_flags
from .handoff import OUTCOME_VALUES, HandoffPacket
from .memory import CustomerMemory
from .metering import FINAL_STATUSES, record_finish
from .service_runtime import CallTimeout, LoopRuntime, ServiceClosedError
from .tool_loader import as_tool_result, open_tools
from .toolbox import ToolBox

__all__ = ["AgentService", "CallTimeout", "INTERRUPTED_REASON", "ServiceClosedError", "WARMUP_QUERY"]

_LOG = logging.getLogger(__name__)
INTERRUPTED_REASON = "interrupted run: the run was cancelled or timed out"
_STOP_WAIT_S = 30.0  # how long an interrupted-run escalation waits for the cancelled run to end
WARMUP_QUERY = "How do I reset my password?"  # neutral, fixed; never tied to a ticket


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value.strip()


def _epoch(iso: Any) -> float | None:
    try:
        return datetime.fromisoformat(iso).timestamp() if isinstance(iso, str) else None
    except ValueError:
        return None


def _generate_id() -> str:
    return f"TCK-{uuid.uuid4().hex[:8].upper()}"


class AgentService(LoopRuntime):
    """One agent runtime per process. See the module docstring.

    `in_process=True` runs the tools in this process (development and tests); `model`, `toolbox` and `retriever`
    can be injected so tests run offline. `call_timeout_s` bounds every call (a real ticket makes several model
    and tool calls, each with its own timeout and retries, so the default is generous)."""

    def __init__(
        self,
        settings=None,
        *,
        in_process: bool = False,
        model=None,
        toolbox: ToolBox | None = None,
        retriever=None,
        call_timeout_s: float = 600.0,
        start_timeout_s: float = 120.0,
        close_timeout_s: float = 30.0,
        warmup: bool | None = None,
        stale_margin_s: float = 30.0,
        clock: Callable[[], float] = time.time,
    ):
        if (toolbox is not None or retriever is not None) and not in_process:
            raise ValueError("toolbox and retriever can only be injected with in_process=True")
        self.settings = settings if settings is not None else get_settings()
        self.call_timeout_s = call_timeout_s
        self.close_timeout_s = close_timeout_s
        self._in_process = in_process
        self._toolbox = toolbox
        self._retriever = retriever
        self._model = model
        self._start_lock = asyncio.Lock()  # id check and reservation for start_ticket (used on the loop only)
        self._outcome_lock = asyncio.Lock()  # "an outcome is recorded once"
        self._busy: dict[str, int] = {}  # ticket id -> runs or decisions in flight in this service (loop only)
        self._runs: dict[str, asyncio.Task] = {}  # ticket id -> the task of its start_ticket run
        self._graph = None
        # N1: a stalled thread may belong to a run live in another runtime (another process, or an older instance
        # after st.cache_resource was cleared). Escalate it only when its last checkpoint is older than
        # call_timeout_s + stale_margin_s: no live run outlives its own call timeout (same timeout everywhere).
        self.stale_margin_s = stale_margin_s
        self._clock = clock
        # R18: one warm-up search after start. None means on over MCP and off in process (tests, development).
        self._warmup = (not in_process) if warmup is None else bool(warmup)
        self.warmup_state = "pending" if self._warmup else "off"  # pending | running | done | failed: <Type> | cancelled
        self.warmup_seconds: float | None = None
        self._start_runtime(start_timeout_s)
        try:
            self.reconciled_at_start = self.reconcile_finishes()
        except Exception as exc:  # noqa: BLE001 - a reconcile failure must not stop the app from starting
            _LOG.warning("reconcile_finishes at start failed: %s", type(exc).__name__)
            self.reconciled_at_start = 0

    # ---- resources (owner task) ----

    def _tools_context(self):
        if not self._in_process:
            return open_tools(self.settings)
        box = self._toolbox
        if box is None and self._retriever is not None:
            box = ToolBox(self.settings, self._retriever, AuditLog(self.settings.audit_path))
        return open_tools(self.settings, in_process=True, toolbox=box)

    async def _open(self, stack: AsyncExitStack) -> None:
        s = self.settings
        tools = await stack.enter_async_context(self._tools_context())
        s.state_db.parent.mkdir(parents=True, exist_ok=True)
        saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(s.state_db)))
        self._tools = list(tools)
        self._audit = AuditLog(s.audit_path)
        self._memory = CustomerMemory(s.memory_db, recall_limit=s.memory_recall, ttl_days=s.memory_ttl_days)
        self._control = control_flags(s)  # R19: its own file, never the checkpointer's
        model = self._model if self._model is not None else make_chat_model(s)
        self._graph = build_agent(s, model, self._tools, self._memory, self._control, self._audit, saver)

    def _after_ready(self) -> None:
        if self._warmup:
            self._spawn(self._warmup_search(), "warm-up search")

    async def _warmup_search(self) -> None:
        """Best effort: one search_kb call straight on the tool, so the MCP server child builds the retriever and
        loads the reranker before the first ticket. It bypasses the graph (no retries, no `tool_call` audit event,
        no ticket's search count). It runs as a tracked background task after the service is ready; `close()`
        cancels and awaits it before the tools close. A failure is logged by type only."""
        tool = next((t for t in self._tools if t.name == "search_kb"), None)
        if tool is None:
            self.warmup_state = "failed: no search_kb tool"
            return
        self.warmup_state = "running"
        started = time.monotonic()
        try:
            raw = await asyncio.wait_for(tool.ainvoke({"query": WARMUP_QUERY}), self.settings.warmup_timeout_s)
        except asyncio.CancelledError:
            self.warmup_state = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001 - best effort; the first ticket just pays the cold start
            self.warmup_state = f"failed: {type(exc).__name__}"
            _LOG.warning("warm-up search failed: %s", type(exc).__name__)
            return
        result = as_tool_result(raw)
        if not result.ok:  # the tool answered, but the search failed: report its error code only
            self.warmup_state = f"failed: {result.error}"
            _LOG.warning("warm-up search failed: %s", result.error)
            return
        self.warmup_state = "done"
        self.warmup_seconds = time.monotonic() - started
        _LOG.info("warm-up search done in %.1f s", self.warmup_seconds)

    # ---- helpers (loop thread) ----

    @staticmethod
    def _config(ticket_id: str) -> dict:
        return {"configurable": {"thread_id": ticket_id}}

    async def _snapshot(self, ticket_id: str):
        return await self._graph.aget_state(self._config(ticket_id))

    @contextmanager
    def _working_on(self, ticket_id: str):
        self._busy[ticket_id] = self._busy.get(ticket_id, 0) + 1
        try:
            yield
        finally:
            self._busy[ticket_id] -= 1
            if not self._busy[ticket_id]:
                del self._busy[ticket_id]

    def _finish(self, result: AgentResult, ticket_id: str) -> AgentResult:
        """Tag a result with its ticket id and, for a handoff card, the reviewer outcome already recorded."""
        update: dict = {"ticket_id": ticket_id}
        if result.packet is not None and result.packet.outcome is None:
            event = audit_index.outcome_event(self._audit.read(), ticket_id)
            if event:
                outcome = {"value": event.get("value"), "note": event.get("note", "")}
                update["packet"] = result.packet.model_copy(update={"outcome": outcome})
        return result.model_copy(update=update)

    async def _id_taken(self, ticket_id: str) -> str | None:
        if ticket_id in self._busy:
            return "a run with this id is in progress"
        if audit_index.started(self._audit.read(), ticket_id):
            return "the audit log already has a ticket_started event for it"
        if (await self._snapshot(ticket_id)).values:
            return "a checkpoint thread already exists for it"
        return None

    # ---- tickets ----

    def new_ticket_id(self) -> str:
        """A fresh ticket id (`TCK-<8 hex>`). The page stores it before calling `start_ticket(..., ticket_id=...)`, so
        it can always reopen the ticket, even when the call is interrupted."""
        return _generate_id()

    def start_ticket(self, customer_id: str, text: str, ticket_id: str | None = None) -> AgentResult:
        """Run a new ticket until it awaits approval or ends. A unique id is generated when none is given; an id
        already used (in progress, logged as started, or with a checkpoint) is refused with ValueError, since its
        events would mix with another run's under one `ticket_finished`. Unknown customer ids are let through.

        If the run does not finish within `call_timeout_s`, it is cancelled and escalated as an interrupted run, and
        CallTimeout (a TimeoutError) is raised with a message saying so."""
        customer_id = _require_text("customer_id", customer_id)
        text = _require_text("ticket text", text)
        generated = ticket_id is None
        ticket_id = _generate_id() if generated else _require_text("ticket_id", ticket_id)
        try:
            return self._call(lambda: self._start(customer_id, text, ticket_id, generated))
        except CallTimeout:
            escalated = self._call(lambda: self._escalate_interrupted(ticket_id), timeout=_STOP_WAIT_S + 60)
        if escalated is not None:
            raise CallTimeout(
                f"The agent did not finish ticket {ticket_id} within {self.call_timeout_s:.0f} s. The run was "
                "stopped and the ticket was escalated to a human (interrupted run)."
            )
        raise CallTimeout(f"The agent did not finish ticket {ticket_id} within {self.call_timeout_s:.0f} s; its "
                          "saved state is unchanged.")

    async def _start(self, customer_id: str, text: str, ticket_id: str, generated: bool) -> AgentResult:
        async with self._start_lock:
            while generated and await self._id_taken(ticket_id):
                ticket_id = _generate_id()
            taken = await self._id_taken(ticket_id)
            if taken:
                raise ValueError(f"ticket id {ticket_id!r} is already used: {taken}")
            self._runs[ticket_id] = asyncio.current_task()
            self._busy[ticket_id] = self._busy.get(ticket_id, 0)  # reserve before the lock is released
        try:
            with self._working_on(ticket_id):
                ticket = Ticket(ticket_id=ticket_id, customer_id=customer_id, text=text)
                result = await run_ticket(self._graph, ticket, ticket_id, self.settings)
        finally:
            self._runs.pop(ticket_id, None)
        return self._finish(result, ticket_id)

    async def _escalate_interrupted(self, ticket_id: str) -> AgentResult | None:
        """After a start_ticket timeout: wait for the cancelled run to end, then escalate the thread if it stopped
        short of an approval card or a final status."""
        task = self._runs.get(ticket_id)
        if task is not None:
            await asyncio.wait([task], timeout=_STOP_WAIT_S)
            if not task.done():
                return None
        if ticket_id in self._busy:
            return None
        result = await escalate_stalled(self._graph, ticket_id, self.settings, INTERRUPTED_REASON)
        return self._finish(result, ticket_id) if result is not None else None

    def decide(self, ticket_id: str, decision: Decision | dict) -> AgentResult:
        """Apply the reviewer's decision to the ticket's approval card (`decision.approval_id` must be the card's
        id). ValueErrors from `resume_ticket` (stale card, invalid edit, supervisor pause) propagate unchanged."""
        ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._decide(ticket_id, decision))

    async def _decide(self, ticket_id: str, decision) -> AgentResult:
        with self._working_on(ticket_id):
            return self._finish(await resume_ticket(self._graph, ticket_id, decision, self.settings), ticket_id)

    def get_ticket(self, ticket_id: str) -> AgentResult | None:
        """The ticket's current result rebuilt from its checkpoint: the pending approval card, or the final
        outcome (with the handoff packet and any recorded reviewer outcome). None for an unknown ticket, and for a
        thread that is neither paused nor final (a run in progress, or one stopped before it saved a state)."""
        ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._get(ticket_id))

    async def _get(self, ticket_id: str) -> AgentResult | None:
        snap = await self._snapshot(ticket_id)
        if not snap.values:
            return None
        if snap.interrupts:
            card = dict(snap.interrupts[0].value)
            messages = list(snap.values.get("messages") or [])
            return AgentResult(status="awaiting_approval", pending=card, messages=messages, ticket_id=ticket_id)
        if snap.values.get("status") not in FINAL_STATUSES:
            return None
        return self._finish(to_result(snap.values), ticket_id)

    def list_pending(self, timeout: float | None = None) -> list[dict]:
        """Tickets awaiting approval, newest first: `{ticket_id, customer_id, tool, tier}`. Candidates are the
        started tickets with no `ticket_finished` event in the audit log; each is confirmed by its checkpoint (a
        pending interrupt), so the list is right after a restart."""
        return self._call(self._pending, timeout)

    async def _pending(self) -> list[dict]:
        out = []
        for ticket_id, customer_id in reversed(audit_index.open_tickets(self._audit.read())):
            snap = await self._snapshot(ticket_id)
            if snap.interrupts:
                card = snap.interrupts[0].value
                customer = (snap.values.get("ticket") or {}).get("customer_id", customer_id)
                out.append({"ticket_id": ticket_id, "customer_id": customer, "tool": card.get("tool"),
                            "tier": card.get("tier")})
        return out

    def list_awaiting_outcome(self, timeout: float | None = None) -> list[dict]:
        """Escalated tickets whose handoff card has no reviewer outcome yet, newest first:
        `{ticket_id, customer_id, reason}` (from the audit log, so it survives a refresh or a restart)."""
        return self._call(self._awaiting_outcome, timeout)

    async def _awaiting_outcome(self) -> list[dict]:
        return audit_index.awaiting_outcome(self._audit.read())

    def run_info(self, ticket_id: str) -> dict:
        """What the audit log says about a ticket: executed writes (`{tool, args}` without ids or keys) and its
        `ticket_finished` event (timings and cost), or None when it has not finished."""
        ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._run_info(ticket_id))

    async def _run_info(self, ticket_id: str) -> dict:
        return audit_index.run_info(self._audit.read(), ticket_id)

    # ---- reviewer outcome ----

    def record_outcome(self, ticket_id: str, value: str, note: str = "") -> HandoffPacket:
        """Record the reviewer's outcome on an escalated ticket's handoff card (audit `outcome` event and an
        `escalation_outcome` memory fact for the customer). The packet comes from the checkpoint, or from the audit
        `escalation` event when the checkpoint is gone. An unknown value, a ticket that is not escalated, and a
        second outcome for one ticket raise ValueError."""
        ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._record_outcome(ticket_id, value, note or ""))

    async def _packet(self, ticket_id: str, events: list[dict]) -> HandoffPacket | None:
        snap = await self._snapshot(ticket_id)
        raw = snap.values.get("packet") if snap.values.get("status") == "escalated" else None
        if raw is None and not snap.values:
            found = [e.get("packet") for e in events if e.get("type") == "escalation" and e.get("ticket_id") == ticket_id]
            raw = found[-1] if found else None
        try:
            return HandoffPacket(**raw) if isinstance(raw, dict) else None
        except ValidationError:
            return None

    async def _record_outcome(self, ticket_id: str, value: str, note: str) -> HandoffPacket:
        if value not in OUTCOME_VALUES:
            raise ValueError(f"unknown outcome {value!r}; allowed values: {', '.join(OUTCOME_VALUES)}")
        async with self._outcome_lock:
            events = self._audit.read()
            if audit_index.outcome_event(events, ticket_id):
                raise ValueError(f"an outcome is already recorded for ticket {ticket_id!r}")
            packet = await self._packet(ticket_id, events)
            if packet is None:
                raise ValueError(f"ticket {ticket_id!r} is not escalated; there is no handoff card to record on")
            return record_reviewer_outcome(packet, self._audit, self._memory, value, note)

    # ---- recovery ----

    def reconcile_finishes(self) -> int:
        """Finish what an earlier run left open, for every started ticket with no `ticket_finished` event and no run
        or decision in flight in this service: a final thread gets its missing `ticket_finished` (finish time = the
        final checkpoint's `created_at`, so `total_seconds` is not inflated by the delay), and a thread that stopped
        short of an approval card or a final status is escalated as an interrupted run, once its last checkpoint is
        older than `call_timeout_s + stale_margin_s` (N1: younger ones may be live in another runtime and are left for
        a later call). Runs once at start and is safe to call again (the sidebar's "Recover interrupted runs");
        returns how many tickets were finished."""
        return self._call(self._reconcile)

    async def _reconcile(self) -> int:
        count = 0
        for ticket_id, _ in audit_index.open_tickets(self._audit.read()):
            if ticket_id in self._busy:
                continue  # a run or decision of this ticket is in flight: never touched
            snap = await self._snapshot(ticket_id)
            if not snap.values or snap.interrupts:
                continue
            if snap.next:
                created = _epoch(snap.created_at)
                if created is not None and self._clock() - created <= self.call_timeout_s + self.stale_margin_s:
                    continue  # too young to be dead: maybe live elsewhere; a later reconcile picks it up
                if await escalate_stalled(self._graph, ticket_id, self.settings, INTERRUPTED_REASON) is not None:
                    count += 1
                continue
            if snap.values.get("status") in FINAL_STATUSES:
                finished_at = _epoch(snap.created_at) or time.time()
                if record_finish(self._audit, snap.values, self.settings, finished_at):
                    count += 1
        return count

    # ---- supervisor pause ----

    def pause(self, value: bool) -> None:
        """Set the supervisor pause flag (SQLite, shared with every process)."""
        self._call(lambda: self._set_paused(bool(value)))

    async def _set_paused(self, value: bool) -> None:
        self._control.set_paused(value)

    def is_paused(self) -> bool:
        return self._call(self._read_paused)

    async def _read_paused(self) -> bool:
        return self._control.is_paused()
