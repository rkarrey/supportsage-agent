"""AgentService (ruling R17): a synchronous facade over the agent graph for the Streamlit pages.

The service owns one background thread running an asyncio event loop. A long-lived *owner* task in that loop opens,
for the service's lifetime, the six tools (the MCP server child process by default), the SQLite checkpointer, the
customer memory, the control flags, the audit log, the chat model and the compiled graph, and closes them again (in
the same task, as the MCP client's cancel scopes require) when `close()` is called.

Every public method submits a coroutine to that loop and blocks with a bounded timeout, so the service can be used
from any number of Streamlit script threads: all graph and checkpointer work happens on the one loop thread, and
the per-thread lock in `agent.py` serializes decisions on one ticket.

Thread ids equal ticket ids. The audit log's `ticket_started` events are the index of tickets the service knows
about (`list_pending`, `reconcile_finishes`); the checkpoint of each thread is the source of truth for its state.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import functools
import logging
import threading
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from datetime import datetime
from typing import Any, TypeVar

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from .agent import (
    AgentResult, Decision, Ticket, build_agent, make_chat_model, record_reviewer_outcome, resume_ticket, run_ticket,
    to_result,
)
from .audit import AuditLog
from .config import get_settings
from .control import ControlFlags
from .guards import INJECTED
from .handoff import OUTCOME_VALUES, HandoffPacket
from .memory import CustomerMemory
from .metering import FINAL_STATUSES, FINISH_EVENT, record_finish
from .tool_loader import open_tools
from .toolbox import ToolBox

__all__ = ["AgentService", "ServiceClosedError"]

_LOG = logging.getLogger(__name__)
T = TypeVar("T")


class ServiceClosedError(RuntimeError):
    """Raised by every call made after `AgentService.close()`."""


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value.strip()


def _epoch(iso: Any) -> float | None:
    try:
        return datetime.fromisoformat(iso).timestamp() if isinstance(iso, str) else None
    except ValueError:
        return None


def _close_weak(ref: weakref.ref) -> None:
    service = ref()
    if service is not None:
        service.close()


class AgentService:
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
        self._lock = threading.Lock()  # guards _closed and _inflight
        self._closed = False
        self._inflight: set[concurrent.futures.Future] = set()
        self._stop: asyncio.Event | None = None
        self._start_lock = asyncio.Lock()  # id check and reservation for start_ticket (used on the loop only)
        self._outcome_lock = asyncio.Lock()  # "an outcome is recorded once"
        self._reserved: set[str] = set()  # ticket ids whose run is starting right now
        self._graph = None

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="agent-service-loop", daemon=True)
        self._thread.start()
        ready: concurrent.futures.Future = concurrent.futures.Future()
        self._owner = asyncio.run_coroutine_threadsafe(self._own(ready), self._loop)
        self._atexit = functools.partial(_close_weak, weakref.ref(self))
        atexit.register(self._atexit)  # Streamlit never calls close(): stop the MCP child at interpreter exit
        try:
            ready.result(timeout=start_timeout_s)
        except BaseException:
            self.close()
            raise
        try:
            self.reconciled_at_start = self.reconcile_finishes()
        except Exception as exc:  # noqa: BLE001 - a reconcile failure must not stop the app from starting
            _LOG.warning("reconcile_finishes at start failed: %s", type(exc).__name__)
            self.reconciled_at_start = 0

    # ---- loop and lifetime ----

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_forever()
        finally:
            pending = [t for t in asyncio.all_tasks(self._loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            self._loop.run_until_complete(self._loop.shutdown_default_executor())
            self._loop.close()

    def _tools_context(self):
        if not self._in_process:
            return open_tools(self.settings)
        box = self._toolbox
        if box is None and self._retriever is not None:
            box = ToolBox(self.settings, self._retriever, AuditLog(self.settings.audit_path))
        return open_tools(self.settings, in_process=True, toolbox=box)

    async def _own(self, ready: concurrent.futures.Future) -> None:
        """Open every resource, report ready, wait for close(), then close them in this same task."""
        s = self.settings
        try:
            async with AsyncExitStack() as stack:
                tools = await stack.enter_async_context(self._tools_context())
                s.state_db.parent.mkdir(parents=True, exist_ok=True)
                saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(s.state_db)))
                self._audit = AuditLog(s.audit_path)
                self._memory = CustomerMemory(s.memory_db, recall_limit=s.memory_recall, ttl_days=s.memory_ttl_days)
                self._control = ControlFlags(s.state_db)
                model = self._model if self._model is not None else make_chat_model(s)
                self._graph = build_agent(s, model, list(tools), self._memory, self._control, self._audit, saver)
                self._stop = asyncio.Event()
                ready.set_result(None)
                await self._stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
                return
            raise

    def close(self) -> None:
        """Stop the loop thread and close the tools (the MCP child exits), the checkpointer and the db handles.
        Calls still running get `close_timeout_s` to finish and are then cancelled. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            inflight = list(self._inflight)
        atexit.unregister(self._atexit)
        if inflight:
            _, late = concurrent.futures.wait(inflight, timeout=self.close_timeout_s)
            for fut in late:
                fut.cancel()
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._owner.result(timeout=self.close_timeout_s)
        except concurrent.futures.TimeoutError:
            self._owner.cancel()
            _LOG.warning("agent service resources did not close in %.0f s; cancelled", self.close_timeout_s)
        except BaseException as exc:  # noqa: BLE001 - a startup failure was already raised to the caller
            _LOG.debug("agent service owner ended with %s", type(exc).__name__)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=self.close_timeout_s)

    def _call(self, factory: Callable[[], Awaitable[T]], timeout: float | None = None) -> T:
        """Run a coroutine on the service loop and wait for it (bounded)."""
        with self._lock:
            if self._closed:
                raise ServiceClosedError("the agent service is closed")
            if threading.current_thread() is self._thread:
                raise RuntimeError("AgentService methods must not be called from its own loop thread")
            fut = asyncio.run_coroutine_threadsafe(factory(), self._loop)
            self._inflight.add(fut)
        try:
            return fut.result(timeout=timeout or self.call_timeout_s)
        except concurrent.futures.TimeoutError:
            if fut.done():
                raise  # the coroutine itself raised a TimeoutError
            fut.cancel()
            raise TimeoutError(f"the agent service call did not finish in {timeout or self.call_timeout_s:.0f} s") from None
        finally:
            with self._lock:
                self._inflight.discard(fut)

    # ---- helpers (loop thread) ----

    @staticmethod
    def _config(ticket_id: str) -> dict:
        return {"configurable": {"thread_id": ticket_id}}

    async def _snapshot(self, ticket_id: str):
        return await self._graph.aget_state(self._config(ticket_id))

    def _outcome_event(self, ticket_id: str, events: list[dict] | None = None) -> dict | None:
        events = self._audit.read() if events is None else events
        return next((e for e in events if e.get("type") == "outcome" and e.get("ticket_id") == ticket_id), None)

    def _finish(self, result: AgentResult, ticket_id: str) -> AgentResult:
        """Tag a result with its ticket id and, for a handoff card, the reviewer outcome already recorded."""
        update: dict = {"ticket_id": ticket_id}
        if result.packet is not None and result.packet.outcome is None:
            event = self._outcome_event(ticket_id)
            if event:
                outcome = {"value": event.get("value"), "note": event.get("note", "")}
                update["packet"] = result.packet.model_copy(update={"outcome": outcome})
        return result.model_copy(update=update)

    def _open_tickets(self, events: list[dict]) -> list[tuple[str, str]]:
        """(ticket_id, customer_id) of every started ticket with no `ticket_finished` event, in log order."""
        finished = {e.get("ticket_id") for e in events if e.get("type") == FINISH_EVENT}
        seen: dict[str, str] = {}
        for e in events:
            tid = e.get("ticket_id")
            if e.get("type") == "ticket_started" and isinstance(tid, str) and tid not in finished and tid not in seen:
                seen[tid] = str(e.get("customer_id", ""))
        return list(seen.items())

    async def _id_taken(self, ticket_id: str) -> str | None:
        if ticket_id in self._reserved:
            return "a run with this id is starting"
        if any(e.get("type") == "ticket_started" and e.get("ticket_id") == ticket_id for e in self._audit.read()):
            return "the audit log already has a ticket_started event for it"
        if (await self._snapshot(ticket_id)).values:
            return "a checkpoint thread already exists for it"
        return None

    # ---- tickets ----

    def start_ticket(self, customer_id: str, text: str, ticket_id: str | None = None) -> AgentResult:
        """Run a new ticket until it awaits approval or ends. A unique id (`TCK-<8 hex>`) is generated when none is
        given; an id already used (logged as started, or with a checkpoint) is refused with ValueError, since its
        events would mix with another run's under one `ticket_finished`. Unknown customer ids are let through."""
        customer_id = _require_text("customer_id", customer_id)
        text = _require_text("ticket text", text)
        if ticket_id is not None:
            ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._start(customer_id, text, ticket_id))

    async def _start(self, customer_id: str, text: str, ticket_id: str | None) -> AgentResult:
        async with self._start_lock:
            if ticket_id is None:
                ticket_id = f"TCK-{uuid.uuid4().hex[:8].upper()}"
                while await self._id_taken(ticket_id):
                    ticket_id = f"TCK-{uuid.uuid4().hex[:8].upper()}"
            else:
                taken = await self._id_taken(ticket_id)
                if taken:
                    raise ValueError(f"ticket id {ticket_id!r} is already used: {taken}")
            self._reserved.add(ticket_id)
        try:
            ticket = Ticket(ticket_id=ticket_id, customer_id=customer_id, text=text)
            result = await run_ticket(self._graph, ticket, ticket_id, self.settings)
        finally:
            self._reserved.discard(ticket_id)
        return self._finish(result, ticket_id)

    def decide(self, ticket_id: str, decision: Decision | dict) -> AgentResult:
        """Apply the reviewer's decision to the ticket's approval card (`decision.approval_id` must be the card's
        id). ValueErrors from `resume_ticket` (stale card, invalid edit, supervisor pause) propagate unchanged."""
        ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._decide(ticket_id, decision))

    async def _decide(self, ticket_id: str, decision) -> AgentResult:
        return self._finish(await resume_ticket(self._graph, ticket_id, decision, self.settings), ticket_id)

    def get_ticket(self, ticket_id: str) -> AgentResult | None:
        """The ticket's current result rebuilt from its checkpoint: the pending approval card, or the final
        outcome (with the handoff packet and any recorded reviewer outcome). None for an unknown ticket, and for a
        thread that is neither paused nor final (still running, or stopped by a crash before a checkpoint)."""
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

    def list_pending(self) -> list[dict]:
        """Tickets awaiting approval, newest first: `{ticket_id, customer_id, tool, tier}`. Candidates are the
        started tickets with no `ticket_finished` event in the audit log; each is confirmed by its checkpoint (a
        pending interrupt), so the list is right after a restart."""
        return self._call(self._pending)

    async def _pending(self) -> list[dict]:
        out = []
        for ticket_id, customer_id in reversed(self._open_tickets(self._audit.read())):
            snap = await self._snapshot(ticket_id)
            if snap.interrupts:
                card = snap.interrupts[0].value
                customer = (snap.values.get("ticket") or {}).get("customer_id", customer_id)
                out.append({"ticket_id": ticket_id, "customer_id": customer, "tool": card.get("tool"),
                            "tier": card.get("tier")})
        return out

    def run_info(self, ticket_id: str) -> dict:
        """What the audit log says about a ticket: executed writes (`{tool, args}` without ids or keys) and its
        `ticket_finished` event (timings and cost), or None when it has not finished."""
        ticket_id = _require_text("ticket_id", ticket_id)
        return self._call(lambda: self._run_info(ticket_id))

    async def _run_info(self, ticket_id: str) -> dict:
        events = self._audit.read()
        own = [e for e in events if e.get("ticket_id") == ticket_id]
        # create_ticket logs write_executed under the NEW ticket's id, so writes are matched by the idempotency keys
        # of this ticket's approval events as well as by ticket id.
        keys = {e.get("idempotency_key") for e in own if e.get("type") == "approval"} - {None}
        writes = [
            {"tool": e.get("tool"), "args": {k: v for k, v in (e.get("args") or {}).items() if k not in INJECTED}}
            for e in events
            if e.get("type") == "write_executed" and (e.get("ticket_id") == ticket_id or e.get("idempotency_key") in keys)
        ]
        finish = next((e for e in own if e.get("type") == FINISH_EVENT), None)
        return {"writes": writes, "finish": finish}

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
            if self._outcome_event(ticket_id, events):
                raise ValueError(f"an outcome is already recorded for ticket {ticket_id!r}")
            packet = await self._packet(ticket_id, events)
            if packet is None:
                raise ValueError(f"ticket {ticket_id!r} is not escalated; there is no handoff card to record on")
            return record_reviewer_outcome(packet, self._audit, self._memory, value, note)

    # ---- metering recovery ----

    def reconcile_finishes(self) -> int:
        """Record the missing `ticket_finished` event of every finished thread (checkpoint status resolved or
        escalated, nothing left to run) that has none, for example after a crash between the final checkpoint and
        the event. The finish time is the final checkpoint's `created_at`, so `total_seconds` is not inflated by
        the time until reconciliation. Runs once at start; returns how many events were recorded."""
        return self._call(self._reconcile)

    async def _reconcile(self) -> int:
        count = 0
        for ticket_id, _ in self._open_tickets(self._audit.read()):
            snap = await self._snapshot(ticket_id)
            if not snap.values or snap.interrupts or snap.next or snap.values.get("status") not in FINAL_STATUSES:
                continue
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
