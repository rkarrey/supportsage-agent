"""Handoff packet built on escalation, plus reviewer outcome recording (spec 5.3).

The packet is assembled from the agent state without any LLM call and without
mutating the state. Missing or oddly typed state keys fall back to defaults.
"""

from __future__ import annotations

import json
import math
from typing import Any

from pydantic import BaseModel

from supportsage_agent.audit import AuditLog

OUTCOME_VALUES = ("resolved_by_human", "guess_right", "guess_wrong", "reassigned")

SUMMARY_MAX = 200
NOTE_MAX = 500
NO_TEXT = "No ticket text"
NO_GUESS = "No recommendation: the agent could not produce a supported answer."
NO_DETAIL = "No further detail recorded."
LOW_CONF_PREFIX = "LOW CONFIDENCE: "


class HandoffPacket(BaseModel):
    ticket_id: str
    ticket_summary: str
    customer: dict
    recommendation: str
    evidence: list[dict]
    tool_trace: list[dict]
    reason: str
    unresolved: list[str]
    low_confidence: bool
    outcome: dict | None = None


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _summary(ticket: dict) -> str:
    text = ticket.get("text")
    collapsed = " ".join(text.split()) if isinstance(text, str) else ""
    if not collapsed:
        return NO_TEXT
    if len(collapsed) > SUMMARY_MAX:
        return collapsed[:SUMMARY_MAX] + "…"
    return collapsed


def _customer(ticket: dict, account: dict) -> dict:
    customer: dict = {}
    cid = account.get("customer_id", ticket.get("customer_id"))
    if cid is None:
        cid = ticket.get("customer_id")
    if cid is not None:
        customer["customer_id"] = cid
    for key in ("name", "plan", "status"):
        if account.get(key) is not None:
            customer[key] = account[key]
    return customer


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        score = float(value)
    except OverflowError:
        return None
    return score if math.isfinite(score) else None


def _evidence(raw: Any) -> list[dict]:
    best: dict[str, float | None] = {}  # insertion order = first appearance
    for item in _list(raw):
        if not isinstance(item, dict):
            continue
        sid = _text(item.get("source_id"))
        if sid is None:
            continue
        score = item.get("rerank_score")
        score = _score(score)
        if sid not in best or (score is not None and (best[sid] is None or score > best[sid])):
            best[sid] = score
    return [{"source_id": sid, "rerank_score": score} for sid, score in best.items()]


def _trace(raw: Any) -> list[dict]:
    out = []
    for item in _list(raw):
        if not isinstance(item, dict) or _text(item.get("name")) is None:
            continue
        try:
            # JSON round trip: an independent, serializable copy.
            out.append(json.loads(json.dumps(item, default=str)))
        except (TypeError, ValueError):
            continue
    return out


def _unresolved(state: dict) -> list[str]:
    lines: list[str] = []
    failure = state.get("failure")
    if isinstance(failure, dict):
        lines.append(f"{failure.get('tool', 'unknown tool')} failed after retries: {failure.get('error', 'unknown error')}")
    for tool in _list(state.get("blocked_writes")):
        if isinstance(tool, str) and tool:
            lines.append(f"write not executed: {tool}")
    lines.extend(n for n in _list(state.get("unresolved_notes")) if isinstance(n, str) and n)
    return lines or [NO_DETAIL]


def build_packet(state: dict, reason: str, low_confidence: bool) -> HandoffPacket:
    state = _dict(state)
    ticket = _dict(state.get("ticket"))
    account = _dict(state.get("account"))
    guess = _text(state.get("best_guess"))
    while guess is not None and guess.startswith(LOW_CONF_PREFIX.strip()):
        guess = _text(guess[len(LOW_CONF_PREFIX.strip()):])
    if guess is None:
        recommendation = NO_GUESS
    elif low_confidence:
        recommendation = LOW_CONF_PREFIX + guess
    else:
        recommendation = guess
    tid = ticket.get("ticket_id")
    return HandoffPacket(
        ticket_id=str(tid) if tid is not None else "unknown",
        ticket_summary=_summary(ticket),
        customer=_customer(ticket, account),
        recommendation=recommendation,
        evidence=_evidence(state.get("evidence")),
        tool_trace=_trace(state.get("tool_trace")),
        reason=str(reason),
        unresolved=_unresolved(state),
        low_confidence=bool(low_confidence),
    )


def record_outcome(packet: HandoffPacket, audit: AuditLog, value: str, note: str = "") -> HandoffPacket:
    if value not in OUTCOME_VALUES:
        raise ValueError(f"unknown outcome {value!r}; allowed values: {', '.join(OUTCOME_VALUES)}")
    note = (note or "")[:NOTE_MAX]
    audit.append("outcome", packet.ticket_id, value=value, note=note)
    return packet.model_copy(deep=True, update={"outcome": {"value": value, "note": note}})
