"""Nodes and routers of the SupportSage agent graph (spec section 5), plus the graph state.

Trusted values (customer_id, ticket_id, idempotency keys) come from code, never from the model. Reads run
through `call_with_retry`; a write becomes a `pending` proposal and runs only after a human decision in the
`approval` node. Graph assembly and the public entry points live in `agent.py`.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

from .agent_prompts import MEMORY_PROMPT, NOT_RUN_MESSAGE, SEARCH_CAP_MESSAGE, TICKET_TEMPLATE, system_prompt
from .approval import NO_FEEDBACK, REJECTED_MESSAGE, Decision, approval_payload, decision_error
from .audit import AuditLog
from .guards import (
    INJECTED,
    WRITE_TOOLS,
    evidence_ok,
    inject_args,
    is_write,
    model_tool_specs,
    search_allowed,
    validate_call,
)
from .handoff import build_packet
from .resilience import call_with_retry
from .tool_loader import as_tool_result

DECLINED_REASON = "agent could not answer from the retrieved passages"
NO_SEARCH_REASON = "no evidence retrieved: no search was run before the reply"
NO_SCORES_REASON = "no evidence retrieved: the searches returned no scored passages"
SEARCH_CAP_ERROR = "search_cap_reached"
# State keys handed to build_packet (handoff.py reads exactly these).
PACKET_KEYS = ("ticket", "account", "best_guess", "evidence", "tool_trace", "failure", "blocked_writes", "unresolved_notes")


class MemoryFact(BaseModel):
    kind: str = Field(description="preference or refund_issued")
    text: str = Field(description="one short line, under 200 characters")


class MemoryFacts(BaseModel):
    facts: list[MemoryFact] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    ticket: dict  # {ticket_id, customer_id, text}
    memories: list[str]
    search_count: int
    best_rerank: float | None
    evidence: list[dict]  # [{source_id, rerank_score}]
    tool_trace: list[dict]  # [{name, args, ok, error, attempts}]
    account: dict | None
    pending: dict | None  # {tool, args (model-visible), call_id, idempotency_key, draft, tier, risk_reason}
    executed_writes: list[dict]  # [{tool, args (as executed), idempotency_key, ok, duplicate}], successful only
    escalation: dict | None  # {reason, low_confidence}
    invalid_calls: int
    failure: dict | None  # {tool, error}
    blocked_writes: list[str]
    best_guess: str | None
    status: str  # running | awaiting_approval | escalated | resolved
    packet: dict | None  # HandoffPacket.model_dump()


# ---- small helpers ----


def _finite_float(value: Any) -> float | None:
    return value if isinstance(value, float) and math.isfinite(value) else None


def _message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content.strip()
    parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in content or []]
    return "".join(p for p in parts if isinstance(p, str)).strip()


def _visible(args: dict) -> dict:
    return {k: v for k, v in (args or {}).items() if k not in INJECTED}


def _tool_message(call_id: str, name: str, content: str, error: bool = False) -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=call_id, name=name or "unknown", status="error" if error else "success")


def _draft_and_risk(name: str, args: dict) -> tuple[str, str]:
    if name == "send_reply":
        return str(args.get("text", "")), "Sends a message to the customer (tier 2)."
    if name == "create_ticket":
        draft = f"New {args.get('priority')} priority ticket: {args.get('summary')}"
        return draft, "Opens a separate follow-up ticket (tier 2)."
    amount = args.get("amount")
    return f"Refund {amount} to the customer: {args.get('reason')}", f"Moves money: refunds {amount} to the customer (tier 3)."


def _executed_refunds(state: AgentState) -> list[dict]:
    """Refunds that ran on this ticket. A `duplicate` entry counts: the ToolBox reports a duplicate only for the
    same key, tool and arguments, which within one thread means a replay after a crash of the run that executed it."""
    return [
        w for w in state.get("executed_writes") or []
        if isinstance(w, dict) and w.get("tool") == "issue_refund" and w.get("ok")
    ]


def _parse_decision(raw: Any, pending: dict, tools: list) -> tuple[Decision | None, str | None]:
    """The reviewer's decision and None, or None and why it cannot be applied. Pure."""
    try:
        decision = Decision.model_validate(raw)
    except ValidationError as exc:
        return None, f"malformed decision ({exc.error_count()} error(s))"
    return decision, decision_error(pending, decision, tools)


def _evidence_failure(best_rerank: float | None, search_count: int, threshold: float) -> str:
    if search_count == 0:
        return NO_SEARCH_REASON
    if best_rerank is None:
        return NO_SCORES_REASON
    return f"weak evidence: best rerank score {best_rerank:.2f} below {threshold}"


def _facts(raw: Any) -> list[tuple[str, str]]:
    data = raw.model_dump() if isinstance(raw, BaseModel) else raw
    items = data.get("facts") if isinstance(data, dict) else None
    out = []
    for item in items if isinstance(items, list) else []:
        item = item.model_dump() if isinstance(item, BaseModel) else item
        if isinstance(item, dict) and isinstance(item.get("kind"), str) and isinstance(item.get("text"), str):
            out.append((item["kind"], item["text"]))
    return out


# ---- nodes ----


class AgentNodes:
    """Graph nodes and routers. Each node returns a partial state update."""

    def __init__(self, settings, model, tools, memory, control, audit: AuditLog, sleep):
        self.settings = settings
        self.model = model
        self.tools = list(tools)
        self.by_name = {t.name: t for t in self.tools}
        self.bound = model.bind_tools(model_tool_specs(self.tools))
        self.memory = memory
        self.control = control  # pause flag: Task 12
        self.audit = audit
        self.sleep = sleep

    # -- recall_memory --
    def recall_memory(self, state: AgentState) -> dict:
        return {"memories": self.memory.recall(state["ticket"]["customer_id"])}

    # -- agent --
    async def agent(self, state: AgentState) -> dict:
        prompt = [SystemMessage(system_prompt(state.get("memories") or [])), *state["messages"]]
        msg = await self.bound.ainvoke(prompt)
        update: dict = {"messages": [msg]}
        if not (msg.tool_calls or msg.invalid_tool_calls):
            if state.get("executed_writes"):  # a decided write already ran: the agent is done (R11)
                update["status"] = "resolved"
            else:
                update["escalation"] = {"reason": DECLINED_REASON, "low_confidence": True}
                update["best_guess"] = _message_text(msg) or None
        return update

    @staticmethod
    def route_after_agent(state: AgentState) -> str:
        if state.get("status") == "resolved":
            return "save_memory"
        return "escalate" if state.get("escalation") else "tools"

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
            replies[call["id"]] = await self._run_read(call, state["ticket"], upd)
        if writes:
            first = self._propose_write(writes[0], upd)
            if first is not None:
                replies[writes[0]["id"]] = first
            for call in writes[1:]:
                why = "only one write is proposed at a time; propose it again after this one is decided."
                replies[call["id"]] = _tool_message(call["id"], call["name"], NOT_RUN_MESSAGE.format(why=why), error=True)

        upd["messages"] = [replies[i] for i in order if i in replies]
        upd["status"] = "awaiting_approval" if upd["pending"] else "running"
        return upd

    def _invalid(self, upd: dict, call_id: str, name: Any, args: Any, error: str) -> ToolMessage:
        upd["invalid_calls"] += 1
        safe_args = _visible(args) if isinstance(args, dict) else {}
        upd["tool_trace"].append({"name": str(name), "args": safe_args, "ok": False, "error": error, "attempts": 0})
        return _tool_message(call_id, str(name), f"Invalid tool call: {error}", error=True)

    def _timeout(self, name: str) -> float:
        return self.settings.timeout_search_s if name == "search_kb" else self.settings.timeout_read_s

    async def _run_read(self, call: dict, ticket: dict, upd: dict) -> ToolMessage:
        name = call["name"]
        if name == "search_kb" and not search_allowed(upd["search_count"], self.settings.search_cap):
            upd["tool_trace"].append(
                {"name": name, "args": dict(call["args"]), "ok": False, "error": SEARCH_CAP_ERROR, "attempts": 0}
            )
            return _tool_message(call["id"], name, SEARCH_CAP_MESSAGE.format(cap=self.settings.search_cap), error=True)

        args = inject_args(call, customer_id=ticket["customer_id"], ticket_id=ticket["ticket_id"], idempotency_key=None)["args"]
        result, attempts = await self._invoke(name, args, self._timeout(name), ticket, upd)
        if name == "search_kb":
            upd["search_count"] += 1  # every executed search counts toward the cap, failed or not
        if not result.ok:
            upd["failure"] = {"tool": name, "error": result.error}
            text = f"Tool {name} failed after {attempts} attempt(s): {result.error}"
            return _tool_message(call["id"], name, text, error=True)
        if name == "search_kb":
            self._record_search(upd, result.data)
        elif name == "get_account":
            upd["account"] = result.data
        return _tool_message(call["id"], name, json.dumps(result.data, default=str, ensure_ascii=False))

    async def _invoke(self, name: str, args: dict, timeout_s: float, ticket: dict, upd: dict):
        """Run one tool call with timeout and bounded retry; log the `tool_call` event and the trace entry."""
        tool = self.by_name[name]

        async def _call():
            return as_tool_result(await tool.ainvoke(args))

        result, attempts = await call_with_retry(
            _call, timeout_s=timeout_s, retries=self.settings.retries, backoff_s=self.settings.backoff_s, sleep=self.sleep
        )
        self.audit.append("tool_call", ticket["ticket_id"], name=name, ok=result.ok, attempts=attempts, error=result.error)
        upd["tool_trace"].append({"name": name, "args": dict(args), "ok": result.ok, "error": result.error, "attempts": attempts})
        return result, attempts

    @staticmethod
    def _record_search(upd: dict, data: Any) -> None:
        """Evidence and best_rerank from a successful search (the count is kept in `_run_read`)."""
        data = data if isinstance(data, dict) else {}
        passages = data.get("passages") if isinstance(data.get("passages"), list) else []
        scores = [_finite_float(data.get("best_rerank")), upd["best_rerank"]]
        for p in passages:
            if isinstance(p, dict):
                upd["evidence"].append({"source_id": p.get("source_id"), "rerank_score": p.get("rerank_score")})
                scores.append(_finite_float(p.get("rerank_score")))
        finite = [s for s in scores if s is not None]
        upd["best_rerank"] = max(finite) if finite else None

    def _propose_write(self, call: dict, upd: dict) -> ToolMessage | None:
        """Turn the first write into `pending`, or escalate a send_reply that fails the rerank gate.

        Returns a ToolMessage only when the write is not proposed; a proposed write gets its ToolMessage
        when the human decides (Task 11).
        """
        name = call["name"]
        args = _visible(call["args"])
        threshold = self.settings.min_rerank_score
        if name == "send_reply" and not evidence_ok(upd["best_rerank"], threshold):
            reason = _evidence_failure(upd["best_rerank"], upd["search_count"], threshold)
            upd["escalation"] = {"reason": reason, "low_confidence": True}
            upd["best_guess"] = str(args.get("text") or "") or None
            why = f"the reply was not proposed ({reason}); the ticket goes to a human."
            return _tool_message(call["id"], name, NOT_RUN_MESSAGE.format(why=why), error=True)
        draft, risk = _draft_and_risk(name, args)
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
        decision, error = _parse_decision(interrupt(payload), pending, self.tools)
        while error:  # resume_ticket checks first; this backstop (a direct Command(resume=...)) asks again, runs nothing
            decision, error = _parse_decision(interrupt({**payload, "error": error}), pending, self.tools)
        ticket, name = state["ticket"], pending["tool"]
        event = {"action": decision.action, "tool": name, "tier": pending["tier"], "edited": decision.action == "edit",
                 "idempotency_key": pending["idempotency_key"]}
        if decision.action == "reject" or decision.feedback:
            event["feedback"] = decision.feedback
        self.audit.append("approval", ticket["ticket_id"], **event)
        if decision.action == "reject":
            text = REJECTED_MESSAGE.format(feedback=decision.feedback.strip() or NO_FEEDBACK)
            return {"messages": [_tool_message(pending["call_id"], name, text, error=True)], "pending": None, "status": "running"}

        visible = _visible(decision.edited_args) if decision.action == "edit" else dict(pending["args"])
        upd = {
            "tool_trace": list(state.get("tool_trace") or []),
            "executed_writes": list(state.get("executed_writes") or []),
            "blocked_writes": list(state.get("blocked_writes") or []),
            "failure": state.get("failure"),
            "pending": None,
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
        result, attempts = await self._invoke(name, args, self.settings.timeout_write_s, ticket, upd)
        if not result.ok:
            upd["failure"] = {"tool": name, "error": result.error}
            if name not in upd["blocked_writes"]:
                upd["blocked_writes"].append(name)
            return _tool_message(call_id, name, f"Tool {name} failed after {attempts} attempt(s): {result.error}", error=True)
        data = result.data if isinstance(result.data, dict) else {}
        upd["executed_writes"].append(
            {"tool": name, "args": dict(args), "idempotency_key": key, "ok": True, "duplicate": bool(data.get("duplicate"))}
        )
        return _tool_message(call_id, name, json.dumps(result.data, default=str, ensure_ascii=False))

    @staticmethod
    def route_after_approval(state: AgentState) -> str:
        return "save_memory" if state.get("status") == "resolved" else "agent"

    # -- escalate --
    def escalate(self, state: AgentState) -> dict:
        esc = state.get("escalation") or {"reason": "escalated", "low_confidence": False}
        view = {k: state.get(k) for k in PACKET_KEYS}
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
            for refund in _executed_refunds(state):
                amount = float(refund["args"]["amount"])
                self.memory.save(ticket["customer_id"], "refund_issued", f"refund of ${amount:.2f} issued on {today}")
        except Exception as exc:  # noqa: BLE001 - memory is best effort
            self.audit.append("memory_save_failed", ticket["ticket_id"], error=type(exc).__name__)
        try:
            allowed = {"preference"}  # the model never authors refund_issued (code does, above) or escalation_outcome
            outcome = f"Ticket outcome: {state.get('status')}. Agent's last answer: {state.get('best_guess') or 'none'}"
            prompt = [SystemMessage(MEMORY_PROMPT), HumanMessage(f"{TICKET_TEMPLATE.format(text=ticket['text'])}\n\n{outcome}")]
            method = getattr(self.settings, "structured_output_method", "json_schema")
            raw = await self.model.with_structured_output(MemoryFacts, method=method).ainvoke(prompt)
            for kind, text in _facts(raw):
                if kind in allowed:
                    self.memory.save(ticket["customer_id"], kind, text)  # code rejects bad facts
        except Exception as exc:  # noqa: BLE001 - memory is best effort
            self.audit.append("memory_save_failed", ticket["ticket_id"], error=type(exc).__name__)
        return {}
