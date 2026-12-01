"""Nodes and routers of the SupportSage agent graph (spec section 5).

Trusted values (customer_id, ticket_id, idempotency keys) come from code, never from the model. Reads run
through `call_with_retry`; a write becomes a `pending` proposal and runs only after a human decision in the
`approval` node. Failures and controls are decided by `escalation.py`; the state and pure helpers live in
`agent_state.py`; graph assembly and the public entry points live in `agent.py`.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from .agent_prompts import (
    MEMORY_PROMPT, NOT_RUN_MESSAGE, NUDGE_PROMPT, SEARCH_CAP_MESSAGE, TICKET_TEMPLATE, system_prompt,
)
from .agent_state import (
    is_plain,
    DECLINED_REASON,
    PACKET_KEYS,
    SEARCH_CAP_ERROR,
    bounded_tool_args,
    AgentState,
    MemoryFacts,
    draft_and_risk,
    evidence_failure,
    executed_refunds,
    facts,
    finite_float,
    message_text,
    not_run,
    parse_decision,
    tool_message,
    model_visible,
)
from .approval import NO_FEEDBACK, REJECTED_MESSAGE, approval_payload
from .audit import AuditLog
from .escalation import (
    INVALID_CALLS_REASON,
    MAX_INVALID_CALLS,
    PAUSE_REASON,
    WRITE_FAILED_REASON,
    call_model,
    chat_fallback,
    escalation,
    fallback_update,
    is_paused,
    over_limit,
    packet_blocked_writes,
    pause_refusal,
    read_fallback,
    redact,
    short_repr,
    write_fallback,
)
from .guards import WRITE_TOOLS, evidence_ok, inject_args, is_write, model_tool_specs, refund_check, search_allowed, validate_call
from .handoff import build_packet
from .metering import add_usage, structured_parts
from .resilience import call_with_retry
from .tool_loader import as_tool_result

__all__ = ["AgentNodes", "AgentState"]


# ---- nodes ----


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


class AgentNodes:
    """Graph nodes and routers. Each node returns a partial state update."""

    def __init__(self, settings, model, tools, memory, control, audit: AuditLog, sleep):
        self.settings = settings
        self.model = model
        self.tools = list(tools)
        self.by_name = {t.name: t for t in self.tools}
        self.bound = model.bind_tools(model_tool_specs(self.tools))
        self.memory = memory
        self.control = control  # the supervisor pause flag, read fresh at each check (never cached)
        self.audit = audit
        self.sleep = sleep
        self.today = utc_today  # build_agent may replace it (tests); read on each agent turn, never stored

    # -- recall_memory (a new ticket while paused escalates here, before any model call) --
    def recall_memory(self, state: AgentState) -> dict:
        if is_paused(self.control):
            return {"memories": [], "escalation": escalation(PAUSE_REASON)}
        return {"memories": self.memory.recall(state["ticket"]["customer_id"])}

    @staticmethod
    def route_after_recall(state: AgentState) -> str:
        return "escalate" if state.get("escalation") else "agent"

    # -- agent --
    async def agent(self, state: AgentState) -> dict:
        prompt = [SystemMessage(system_prompt(state.get("memories") or [], self.today())), *state["messages"]]
        if is_plain(state["messages"][-1]):  # R18: we are here after a nudge; the correction is never stored
            prompt.append(HumanMessage(NUDGE_PROMPT))
        msg, exc = await call_model(self.bound, prompt, self.settings, self.sleep)
        if msg is None:  # the chat model is down after retries: error_fallback, never a guess
            fb = chat_fallback(exc, self.settings.api_key)
            return {"fallback": fb, "failure": {"tool": fb["tool"], "error": fb["error"]}}
        metrics = add_usage(state.get("metrics"), msg)  # R16: token counts from the response's usage_metadata
        msg = bounded_tool_args(msg)  # the checkpointer cannot store ints beyond 64 bits
        update: dict = {"messages": [msg], "metrics": metrics}
        if not (msg.tool_calls or msg.invalid_tool_calls):
            if state.get("failure") or state.get("blocked_writes"):  # R11: a failed write never resolves
                update["escalation"] = escalation(WRITE_FAILED_REASON)
                update["best_guess"] = message_text(msg) or None
            elif state.get("executed_writes"):  # a decided write already ran: the agent is done (R11)
                update["status"] = "resolved"
            else:
                good = evidence_ok(state.get("best_rerank"), self.settings.min_rerank_score)
                if good and not state.get("plain_nudges", 0):  # R18: ask once more to call send_reply
                    update["plain_nudges"] = 1
                    self.audit.append("nudge", state["ticket"]["ticket_id"], best_rerank=state.get("best_rerank"))
                else:
                    update["escalation"] = escalation(DECLINED_REASON, low_confidence=not good)
                    update["best_guess"] = message_text(msg) or None
        return update

    @staticmethod
    def route_after_agent(state: AgentState) -> str:
        if state.get("fallback"):
            return "error_fallback"
        if state.get("status") == "resolved":
            return "save_memory"
        if state.get("escalation"):
            return "escalate"
        return "agent" if is_plain(state["messages"][-1]) else "tools"  # a plain answer here was just nudged

    # -- tools --
    async def tools_node(self, state: AgentState) -> dict:
        msg: AIMessage = state["messages"][-1]
        upd = {
            "search_count": state.get("search_count", 0),
            "best_rerank": state.get("best_rerank"),
            "evidence": list(state.get("evidence") or []),
            "tool_trace": list(state.get("tool_trace") or []),
            "account": state.get("account"),
            "failure": state.get("failure"),
            "fallback": None,
            "invalid_calls": state.get("invalid_calls", 0),
            "pending": None,
            "escalation": None,
            "best_guess": state.get("best_guess"),
        }
        replies: dict[str, ToolMessage] = {}
        order = [c.get("id") for c in msg.invalid_tool_calls] + [c["id"] for c in msg.tool_calls]
        for bad in msg.invalid_tool_calls:
            replies[bad.get("id")] = self._invalid(upd, bad.get("id"), bad.get("name"), {}, bad.get("error") or "malformed tool call")

        reads, writes = [], []
        for call in msg.tool_calls:
            error = validate_call(call, self.tools)  # always before inject_args
            if error:
                replies[call["id"]] = self._invalid(upd, call["id"], call.get("name"), call.get("args"), error)
            else:
                (writes if is_write(call["name"]) else reads).append(call)

        for call in reads:  # reads first, so a search in the same message counts as evidence
            stop = self._stop_reason(upd)
            replies[call["id"]] = (
                not_run(call, stop) if stop else await self._run_read(call, state["ticket"], upd)
            )
        stop = self._stop_reason(upd)
        for i, call in enumerate(writes):
            if stop:
                replies[call["id"]] = not_run(call, stop)
            elif i == 0:
                first = self._propose_write(call, upd, state)
                if first is not None:
                    replies[call["id"]] = first
                stop = self._stop_reason(upd)  # an invalid refund amount can be the second invalid call
            else:
                why = "only one write is proposed at a time; propose it again after this one is decided."
                replies[call["id"]] = tool_message(call["id"], call["name"], NOT_RUN_MESSAGE.format(why=why), error=True)

        if stop and not upd["fallback"] and not upd["escalation"]:
            upd["escalation"] = escalation(INVALID_CALLS_REASON)
        if upd["fallback"] or upd["escalation"]:
            upd["pending"] = None  # nothing is proposed once the ticket is going to a human
        upd["messages"] = [replies[i] for i in order if i in replies]
        upd["status"] = "awaiting_approval" if upd["pending"] else "running"
        return upd

    @staticmethod
    def _stop_reason(upd: dict) -> str | None:
        """Why no further call in this message may run: a failure, an escalation, or the second invalid call."""
        if upd["fallback"]:
            return upd["fallback"]["reason"]
        if upd["escalation"]:
            return upd["escalation"]["reason"]
        if upd["invalid_calls"] >= MAX_INVALID_CALLS:
            return INVALID_CALLS_REASON
        return None

    def _invalid(self, upd: dict, call_id: str, name: Any, args: Any, error: str) -> ToolMessage:
        upd["invalid_calls"] += 1
        safe_args = model_visible(args) if isinstance(args, dict) else {}
        upd["tool_trace"].append({"name": str(name), "args": safe_args, "ok": False, "error": error, "attempts": 0})
        return tool_message(call_id, str(name), f"Invalid tool call: {error}", error=True)

    def _timeout(self, name: str) -> float:
        return self.settings.timeout_search_s if name == "search_kb" else self.settings.timeout_read_s

    async def _run_read(self, call: dict, ticket: dict, upd: dict) -> ToolMessage:
        name = call["name"]
        if name == "search_kb" and not search_allowed(upd["search_count"], self.settings.search_cap):
            upd["tool_trace"].append(
                {"name": name, "args": dict(call["args"]), "ok": False, "error": SEARCH_CAP_ERROR, "attempts": 0}
            )
            return tool_message(call["id"], name, SEARCH_CAP_MESSAGE.format(cap=self.settings.search_cap), error=True)

        args = inject_args(call, customer_id=ticket["customer_id"], ticket_id=ticket["ticket_id"], idempotency_key=None)["args"]
        result, attempts, _ = await self._invoke(name, args, self._timeout(name), ticket, upd)
        if name == "search_kb":
            upd["search_count"] += 1  # every executed search counts toward the cap, failed or not
        if not result.ok:
            fallback = read_fallback(name, result)
            if fallback is None:  # an invalid input: back to the agent, counted as an invalid call
                upd["invalid_calls"] += 1
                return tool_message(call["id"], name, f"Invalid tool call: {name} rejected the input: {result.error}", error=True)
            upd["failure"] = {"tool": name, "error": result.error}
            upd["fallback"] = fallback
            text = f"Tool {name} failed after {attempts} attempt(s): {result.error}"
            return tool_message(call["id"], name, text, error=True)
        if name == "search_kb":
            self._record_search(upd, result.data)
        elif name == "get_account":
            upd["account"] = result.data
        return tool_message(call["id"], name, json.dumps(result.data, default=str, ensure_ascii=False))

    async def _invoke(self, name: str, args: dict, timeout_s: float, ticket: dict, upd: dict):
        """Run one tool call with timeout and bounded retry; log the `tool_call` event and the trace entry.

        Returns (result, attempts, timed_out): `timed_out` is True when any attempt was cancelled by its timeout,
        which for a write means that attempt may still have executed. An attempt that started but never returned
        or raised was cancelled by `call_with_retry`'s timeout (its signature and return value stay unchanged)."""
        tool = self.by_name[name]
        counts = {"started": 0, "ended": 0}

        async def _call():
            counts["started"] += 1
            try:
                result = as_tool_result(await tool.ainvoke(args))
            except Exception:  # a cancelled attempt raises CancelledError (a BaseException) and is not counted
                counts["ended"] += 1
                raise
            counts["ended"] += 1
            return result

        result, attempts = await call_with_retry(
            _call, timeout_s=timeout_s, retries=self.settings.retries, backoff_s=self.settings.backoff_s, sleep=self.sleep
        )
        if result.error:  # an exception message can carry a key or auth header: redact before it is stored or shown
            result = result.model_copy(update={"error": redact(result.error, self.settings.api_key)})
        self.audit.append("tool_call", ticket["ticket_id"], name=name, ok=result.ok, attempts=attempts, error=result.error)
        upd["tool_trace"].append({"name": name, "args": dict(args), "ok": result.ok, "error": result.error, "attempts": attempts})
        return result, attempts, counts["started"] > counts["ended"]

    @staticmethod
    def _record_search(upd: dict, data: Any) -> None:
        """Evidence and best_rerank from a successful search (the count is kept in `_run_read`)."""
        data = data if isinstance(data, dict) else {}
        passages = data.get("passages") if isinstance(data.get("passages"), list) else []
        scores = [finite_float(data.get("best_rerank")), upd["best_rerank"]]
        for p in passages:
            if isinstance(p, dict):
                upd["evidence"].append({"source_id": p.get("source_id"), "rerank_score": p.get("rerank_score")})
                scores.append(finite_float(p.get("rerank_score")))
        finite = [s for s in scores if s is not None]
        upd["best_rerank"] = max(finite) if finite else None

    def _propose_write(self, call: dict, upd: dict, state: AgentState) -> ToolMessage | None:
        """Turn the first write into `pending`, or refuse it in code: the pause switch, a write that already failed,
        the refund limit and the rerank gate for send_reply are all checked here, before any approval card exists.

        Returns a ToolMessage only when the write is not proposed; a proposed write gets its ToolMessage
        when the human decides.
        """
        name = call["name"]
        args = model_visible(call["args"])
        refused = None
        if is_paused(self.control):  # read fresh for every proposed write
            upd["escalation"] = escalation(PAUSE_REASON)
            upd["best_guess"] = f"Proposed {name} (not proposed for approval: the pause is on): {draft_and_risk(name, args)[0]}"
            refused = PAUSE_REASON
        elif name in (state.get("blocked_writes") or []):
            upd["escalation"] = escalation(f"{name} failed earlier in this ticket and is not proposed again")
            refused = upd["escalation"]["reason"]
        elif name == "issue_refund":
            verdict = refund_check(args.get("amount"), self.settings.refund_limit)
            if verdict == "invalid":
                return self._invalid(upd, call["id"], name, args, f"invalid refund amount: {short_repr(args.get('amount'))}")
            if verdict == "over_limit":
                upd["escalation"], upd["best_guess"] = over_limit(args, self.settings.refund_limit)
                refused = upd["escalation"]["reason"]
        if refused:
            return not_run(call, refused)
        threshold = self.settings.min_rerank_score
        if name == "send_reply" and not evidence_ok(upd["best_rerank"], threshold):
            reason = evidence_failure(upd["best_rerank"], upd["search_count"], threshold)
            upd["escalation"] = {"reason": reason, "low_confidence": True}
            upd["best_guess"] = str(args.get("text") or "") or None
            why = f"the reply was not proposed ({reason}); the ticket goes to a human."
            return tool_message(call["id"], name, NOT_RUN_MESSAGE.format(why=why), error=True)
        draft, risk = draft_and_risk(name, args)
        upd["pending"] = {
            "tool": name,
            "args": args,
            "call_id": call["id"],
            "idempotency_key": uuid.uuid4().hex,
            "draft": draft,
            "tier": WRITE_TOOLS[name],
            "risk_reason": risk,
        }
        return None

    @staticmethod
    def route_after_tools(state: AgentState) -> str:
        if state.get("fallback"):
            return "error_fallback"
        if state.get("escalation"):
            return "escalate"
        if state.get("pending"):
            return "approval"
        return "agent"

    # -- approval (human in the loop) --
    async def approval(self, state: AgentState) -> dict:
        """Pause for the human decision, then apply it. LangGraph re-runs this node from its start on resume, so
        nothing before `interrupt()` may have a side effect: building the payload is pure."""
        pending = state["pending"]
        payload = approval_payload(state)
        first = {**payload, "error": state["approval_error"]} if state.get("approval_error") else payload
        decision, error = parse_decision(interrupt(first), pending, self.tools)
        # resume_ticket checks first; this backstop (a direct Command(resume=...)) asks again and runs nothing. These
        # checks do not depend on time, so a refused value stays refused when LangGraph replays resume values by index.
        while error:
            decision, error = parse_decision(interrupt({**payload, "error": error}), pending, self.tools)
        refusal = pause_refusal(decision.action, self.control, self.audit, pending["idempotency_key"])
        if refusal:
            # The pause can be lifted later, so a refused value must not stay in this task's resume list (a replay
            # would apply it over the reviewer's next decision). End the task with the card kept; the router starts
            # a fresh `approval` task, whose resume list is empty.
            return {"approval_error": refusal, "status": "awaiting_approval"}
        ticket, name = state["ticket"], pending["tool"]
        event = {"action": decision.action, "tool": name, "tier": pending["tier"], "edited": decision.action == "edit",
                 "idempotency_key": pending["idempotency_key"]}
        if decision.action == "reject" or decision.feedback:
            event["feedback"] = decision.feedback
        self.audit.append("approval", ticket["ticket_id"], **event)
        if decision.action == "reject":
            text = REJECTED_MESSAGE.format(feedback=decision.feedback.strip() or NO_FEEDBACK)
            return {"messages": [tool_message(pending["call_id"], name, text, error=True)], "pending": None,
                    "status": "running", "approval_error": None}

        visible = model_visible(decision.edited_args) if decision.action == "edit" else dict(pending["args"])
        upd = {
            "tool_trace": list(state.get("tool_trace") or []),
            "executed_writes": list(state.get("executed_writes") or []),
            "blocked_writes": list(state.get("blocked_writes") or []),
            "failure": state.get("failure"),
            "pending": None,
            "approval_error": None,
        }
        msg = await self._run_write(pending, visible, ticket, upd)
        upd["messages"] = [msg]
        upd["status"] = "resolved" if name == "send_reply" and msg.status == "success" else "running"
        return upd

    async def _run_write(self, pending: dict, visible: dict, ticket: dict, upd: dict) -> ToolMessage:
        """Execute the decided write with the trusted ids and the key stored at proposal time (never a new one)."""
        name, call_id, key = pending["tool"], pending["call_id"], pending["idempotency_key"]
        call = {"name": name, "args": visible, "id": call_id, "type": "tool_call"}
        args = inject_args(call, customer_id=ticket["customer_id"], ticket_id=ticket["ticket_id"], idempotency_key=key)["args"]
        result, attempts, timed_out = await self._invoke(name, args, self.settings.timeout_write_s, ticket, upd)
        if not result.ok:  # every failed write ends the ticket through error_fallback (R14)
            upd["failure"] = {"tool": name, "error": result.error}
            upd["fallback"] = write_fallback(name, result, key, timed_out)
            if name not in upd["blocked_writes"]:
                upd["blocked_writes"].append(name)
            return tool_message(call_id, name, f"Tool {name} failed after {attempts} attempt(s): {result.error}", error=True)
        data = result.data if isinstance(result.data, dict) else {}
        upd["executed_writes"].append(
            {"tool": name, "args": dict(args), "idempotency_key": key, "ok": True, "duplicate": bool(data.get("duplicate"))}
        )
        return tool_message(call_id, name, json.dumps(result.data, default=str, ensure_ascii=False))

    @staticmethod
    def route_after_approval(state: AgentState) -> str:
        if state.get("approval_error"):
            return "approval"  # a decision refused by the pause: ask again in a fresh task
        if state.get("fallback"):
            return "error_fallback"
        return "save_memory" if state.get("status") == "resolved" else "agent"

    # -- error_fallback: a tool or the chat model failed; the ticket goes to a human (spec 5.5) --
    def error_fallback(self, state: AgentState) -> dict:
        return fallback_update(state, self.audit)

    # -- escalate --
    def escalate(self, state: AgentState) -> dict:
        esc = state.get("escalation") or {"reason": "escalated", "low_confidence": False}
        view = {k: state.get(k) for k in PACKET_KEYS}
        view["blocked_writes"] = packet_blocked_writes(state)
        packet = build_packet(view, esc["reason"], bool(esc["low_confidence"]))
        dumped = packet.model_dump()
        self.audit.append(
            "escalation", state["ticket"]["ticket_id"], reason=esc["reason"], low_confidence=bool(esc["low_confidence"]), packet=dumped
        )
        return {"status": "escalated", "packet": dumped}

    # -- save_memory (best effort; never fails the ticket) --
    async def save_memory(self, state: AgentState) -> dict:
        ticket = state["ticket"]
        try:  # refund facts are written by code from the executed write, for this ticket's customer only
            today = datetime.now(timezone.utc).date().isoformat()
            for refund in executed_refunds(state):
                amount = float(refund["args"]["amount"])
                self.memory.save(ticket["customer_id"], "refund_issued", f"refund of ${amount:.2f} issued on {today}")
        except Exception as exc:  # noqa: BLE001 - memory is best effort
            self.audit.append("memory_save_failed", ticket["ticket_id"], error=type(exc).__name__)
        if not any(isinstance(m, AIMessage) for m in state.get("messages") or []):
            return {}  # the agent never answered (paused before it ran, or the model is down): no model call
        update: dict = {}
        try:
            allowed = {"preference"}  # the model never authors refund_issued (code does, above) or escalation_outcome
            outcome = f"Ticket outcome: {state.get('status')}. Agent's last answer: {state.get('best_guess') or 'none'}"
            prompt = [SystemMessage(MEMORY_PROMPT), HumanMessage(f"{TICKET_TEMPLATE.format(text=ticket['text'])}\n\n{outcome}")]
            method = getattr(self.settings, "structured_output_method", "json_schema")
            out = await self.model.with_structured_output(MemoryFacts, method=method, include_raw=True).ainvoke(prompt)
            raw, parsed, error = structured_parts(out)
            if raw is not None:  # R16: the extraction call's tokens, when the response exposes them
                update["metrics"] = add_usage(state.get("metrics"), raw)
            if error is not None:
                raise error
            for kind, text in facts(parsed):
                if kind in allowed:
                    self.memory.save(ticket["customer_id"], kind, text)  # code rejects bad facts
        except Exception as exc:  # noqa: BLE001 - memory is best effort
            self.audit.append("memory_save_failed", ticket["ticket_id"], error=type(exc).__name__)
        return update
