"""The human decision on a proposed write (spec 5.1, 5.2): the decision model, the card payload and its checks.

Everything here is pure: building the interrupt payload and validating a decision have no side effects, so
they are safe to run before `interrupt()` (LangGraph re-runs the approval node from its start on resume).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from .guards import oversized_int, validate_call

REJECTED_MESSAGE = "Rejected by the reviewer: {feedback}"
NO_FEEDBACK = "no feedback given"
STALE_DECISION = "the decision is for a different or already-decided approval"


class Decision(BaseModel):
    """A reviewer's decision on one approval card. `approval_id` must be the card's id, so a stale or duplicated
    decision can never be applied to a later proposal the reviewer has not seen."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str
    action: Literal["approve", "edit", "reject"]
    edited_args: dict | None = None
    feedback: str = ""


def approval_payload(state: dict) -> dict:
    """The approval card: the proposed tool and arguments, the draft, the cited sources, the risk reason and tier.

    `approval_id` is the proposal's stored idempotency key, exposed as an opaque id that decisions must echo; it
    is only compared, and the key used for execution is still read from state."""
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
        "approval_id": pending["idempotency_key"],
    }


def decision_error(pending: dict, decision: Decision, tools: list) -> str | None:
    """Why a decision cannot be applied to this pending write, or None when it can."""
    if decision.approval_id != pending["idempotency_key"]:
        return STALE_DECISION
    if decision.action != "edit":
        if decision.edited_args is not None:
            return f"edited_args is only allowed with action 'edit', not {decision.action!r}"
        return None
    if decision.edited_args is None:
        return "action 'edit' requires edited_args"
    if oversized_int(decision.edited_args):  # the checkpointer cannot store it; checked before anything resumes
        return "edited_args contain an integer too large to store (beyond 64 bits)"
    call = {"name": pending["tool"], "args": decision.edited_args, "id": pending["call_id"], "type": "tool_call"}
    return validate_call(call, tools)
