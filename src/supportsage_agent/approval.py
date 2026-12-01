"""The human decision on a proposed write (spec 5.1, 5.2): the decision model, the card payload and its checks.

Everything here is pure: building the interrupt payload and validating a decision have no side effects, so
they are safe to run before `interrupt()` (LangGraph re-runs the approval node from its start on resume).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from .guards import validate_call

REJECTED_MESSAGE = "Rejected by the reviewer: {feedback}"
NO_FEEDBACK = "no feedback given"


class Decision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    edited_args: dict | None = None
    feedback: str = ""


def approval_payload(state: dict) -> dict:
    """The approval card: the proposed tool and arguments, the draft, the cited sources, the risk reason and tier."""
    pending = state["pending"]
    sources, seen = [], set()
    for item in state.get("evidence") or []:
        source_id = item.get("source_id") if isinstance(item, dict) else None
        if source_id is None or source_id in seen:
            continue
        seen.add(source_id)
        sources.append({"source_id": source_id, "rerank_score": item.get("rerank_score")})
    return {
        "tool": pending["tool"],
        "args": dict(pending["args"]),
        "draft": pending["draft"],
        "sources": sources,
        "risk_reason": pending["risk_reason"],
        "tier": pending["tier"],
    }


def decision_error(pending: dict, decision: Decision, tools: list) -> str | None:
    """Why a decision cannot be applied to this pending write, or None when it can."""
    if decision.action != "edit":
        if decision.edited_args is not None:
            return f"edited_args is only allowed with action 'edit', not {decision.action!r}"
        return None
    if decision.edited_args is None:
        return "action 'edit' requires edited_args"
    call = {"name": pending["tool"], "args": decision.edited_args, "id": pending["call_id"], "type": "tool_call"}
    return validate_call(call, tools)
