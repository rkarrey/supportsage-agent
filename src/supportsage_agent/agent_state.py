"""Graph state, the memory-fact schema and the pure helpers shared by the agent nodes (spec section 5).

Nothing here has a side effect or reads settings; the nodes live in `agent_nodes.py`.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

from .agent_prompts import NOT_RUN_MESSAGE
from .approval import Decision, decision_error
from .guards import INJECTED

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
    approval_error: str | None  # why the last decision was refused (R15 pause); shown on the re-asked card
    pending: dict | None  # {tool, args (model-visible), call_id, idempotency_key, draft, tier, risk_reason}
    executed_writes: list[dict]  # [{tool, args (as executed), idempotency_key, ok, duplicate}], successful only
    escalation: dict | None  # {reason, low_confidence}
    invalid_calls: int
    failure: dict | None  # {tool, error}: a tool or the chat model failed (never an invalid input)
    fallback: dict | None  # {tool, error, reason, idempotency_key?, outcome?}: routes to error_fallback (R14)
    blocked_writes: list[str]
    unresolved_notes: list[str]  # extra "could not resolve" lines for the packet
    best_guess: str | None
    status: str  # running | awaiting_approval | escalated | resolved
    packet: dict | None  # HandoffPacket.model_dump()
    metrics: dict  # {node_seconds: {node: seconds}, tokens_in, tokens_out} (metering.py, R16)
    started_at: float | None  # epoch seconds when run_ticket started the ticket (total time includes human waits)
    plain_nudges: int  # R18: plain-text answers nudged towards send_reply (at most 1); read with .get(..., 0)


# ---- small helpers ----


def finite_float(value: Any) -> float | None:
    return value if isinstance(value, float) and math.isfinite(value) else None


def is_plain(msg: Any) -> bool:
    """An AI message with no tool calls (valid or invalid): a plain-text answer."""
    return isinstance(msg, AIMessage) and not msg.tool_calls and not msg.invalid_tool_calls


def message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content.strip()
    parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in content or []]
    return "".join(p for p in parts if isinstance(p, str)).strip()


_INT64 = 2**63


def _bounded(value: Any) -> Any:
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= _INT64:
        return f"<integer too large: {value.bit_length()} bits>"
    if isinstance(value, dict):
        return {k: _bounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_bounded(v) for v in value]
    return value


def bounded_tool_args(msg: AIMessage) -> AIMessage:
    """The model message with any integer beyond 64 bits in its tool-call arguments replaced by a short marker
    string. The checkpointer (msgpack) cannot store such an int, and the marker fails schema validation, so the
    call is an ordinary invalid call instead of a crash."""
    calls = [{**c, "args": _bounded(c.get("args"))} for c in msg.tool_calls]
    return msg if calls == msg.tool_calls else msg.model_copy(update={"tool_calls": calls})


def model_visible(args: dict) -> dict:
    return {k: v for k, v in (args or {}).items() if k not in INJECTED}


def tool_message(call_id: str, name: str, content: str, error: bool = False) -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=call_id, name=name or "unknown", status="error" if error else "success")


def not_run(call: dict, reason: str) -> ToolMessage:
    why = f"the ticket goes to a human ({reason})."
    return tool_message(call["id"], call["name"], NOT_RUN_MESSAGE.format(why=why), error=True)


def draft_and_risk(name: str, args: dict) -> tuple[str, str]:
    if name == "send_reply":
        return str(args.get("text", "")), "Sends a message to the customer (tier 2)."
    if name == "create_ticket":
        draft = f"New {args.get('priority')} priority ticket: {args.get('summary')}"
        return draft, "Opens a separate follow-up ticket (tier 2)."
    amount = args.get("amount")
    return f"Refund {amount} to the customer: {args.get('reason')}", f"Moves money: refunds {amount} to the customer (tier 3)."


def executed_refunds(state: AgentState) -> list[dict]:
    """Refunds that ran on this ticket. A `duplicate` entry counts: the ToolBox reports a duplicate only for the
    same key, tool and arguments, which within one thread means a replay after a crash of the run that executed it."""
    return [
        w for w in state.get("executed_writes") or []
        if isinstance(w, dict) and w.get("tool") == "issue_refund" and w.get("ok")
    ]


def parse_decision(raw: Any, pending: dict, tools: list) -> tuple[Decision | None, str | None]:
    """The reviewer's decision and None, or None and why it cannot be applied. Pure."""
    try:
        decision = Decision.model_validate(raw)
    except ValidationError as exc:
        return None, f"malformed decision ({exc.error_count()} error(s))"
    return decision, decision_error(pending, decision, tools)


def evidence_failure(best_rerank: float | None, search_count: int, threshold: float) -> str:
    if search_count == 0:
        return NO_SEARCH_REASON
    if best_rerank is None:
        return NO_SCORES_REASON
    return f"weak evidence: best rerank score {best_rerank:.2f} below {threshold}"


def facts(raw: Any) -> list[tuple[str, str]]:
    data = raw.model_dump() if isinstance(raw, BaseModel) else raw
    items = data.get("facts") if isinstance(data, dict) else None
    out = []
    for item in items if isinstance(items, list) else []:
        item = item.model_dump() if isinstance(item, BaseModel) else item
        if isinstance(item, dict) and isinstance(item.get("kind"), str) and isinstance(item.get("text"), str):
            out.append((item["kind"], item["text"]))
    return out
