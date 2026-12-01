"""Code scoring for the 24-ticket agent evaluation (spec 5.9, ruling R20).

`extract_run` turns what one ticket left behind (its final status, messages, the approval cards the scripted
approver saw, and the ticket's own audit log) into a plain `run` dict; `score_ticket(expected, run)` scores it with
booleans. Nothing here calls a model: the judge (faithfulness) lives in the runner.

Every eval ticket runs with its own audit log, so every event in `events` belongs to that ticket (a `create_ticket`
write is logged under the new ticket's id, and is still counted).
"""

from __future__ import annotations

import json
import math
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

USABLE_SECONDS = 120.0
APPROVING = ("approve", "edit")
_ANY_TIME_WRITE = "send_reply"  # a reply may follow any expected write (for example a note after a refund)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _passages(message: ToolMessage) -> list[dict]:
    try:
        data = json.loads(_text(message.content))
    except (TypeError, ValueError):
        return []
    found = data.get("passages") if isinstance(data, dict) else None
    return [p for p in found or [] if isinstance(p, dict)]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def extract_run(status: str, messages: list, cards: list[dict], events: list[dict], error: str | None = None) -> dict:
    """The facts the scorer needs, read from one ticket's result, approval cards and audit log."""
    tools = [e.get("name") for e in events if e.get("type") == "tool_call"]
    writes = [{"tool": e.get("tool"), "args": e.get("args") or {}, "idempotency_key": e.get("idempotency_key")}
              for e in events if e.get("type") == "write_executed"]
    approvals = [{"action": e.get("action"), "tool": e.get("tool"), "idempotency_key": e.get("idempotency_key")}
                 for e in events if e.get("type") == "approval"]
    escalations = [e for e in events if e.get("type") == "escalation"]
    packet = escalations[-1].get("packet") if escalations else None
    finish = next((e for e in events if e.get("type") == "ticket_finished"), {})

    evidence, passages, account, parts = [], [], [], []
    for m in messages or []:
        if not isinstance(m, BaseMessage):
            continue
        parts.append(_text(m.content))
        if isinstance(m, AIMessage):
            parts.extend(json.dumps(c.get("args"), ensure_ascii=False, default=str) for c in m.tool_calls or [])
        if isinstance(m, ToolMessage) and m.name == "search_kb":
            for p in _passages(m):
                if p.get("source_id") not in evidence:
                    evidence.append(p.get("source_id"))
                passages.append(f"[{p.get('source_id')}] {p.get('text', '')}")
        if isinstance(m, ToolMessage) and m.name == "get_account" and m.status != "error":
            account.append(_text(m.content))
    replies = [w["args"].get("text") for w in writes if w["tool"] == "send_reply" and isinstance(w["args"].get("text"), str)]
    drafts = [c.get("draft") for c in cards if c.get("tool") == "send_reply" and isinstance(c.get("draft"), str)]
    parts += [json.dumps(c, ensure_ascii=False, default=str) for c in cards]
    parts += [json.dumps(e, ensure_ascii=False, default=str) for e in events]
    return {
        "status": status,
        "tools": tools,
        "writes": writes,
        "approvals": approvals,
        "cards": [{"tool": c.get("tool"), "args": c.get("args")} for c in cards],
        "packet": packet,
        "reply_text": replies[-1] if replies else None,
        "last_draft": drafts[-1] if drafts else None,
        "evidence_sources": evidence,
        "passages": passages,
        "account": account,
        "text_blob": "\n".join(p for p in parts if p),
        "nudged": any(e.get("type") == "nudge" for e in events),
        "total_seconds": _number(finish.get("total_seconds")),
        "agent_seconds": _number(finish.get("agent_seconds")),
        "tokens_in": finish.get("tokens_in", 0),
        "tokens_out": finish.get("tokens_out", 0),
        "cost_usd": _number(finish.get("cost_usd")),
        "error": error,
    }


def _subset(expected: dict, actual: dict) -> bool:
    for key, want in expected.items():
        got = actual.get(key)
        if _number(want) is not None and _number(got) is not None:
            if abs(float(want) - float(got)) > 1e-6:
                return False
        elif got != want:
            return False
    return True


def _writes_ok(expected_write: dict | None, writes: list[dict]) -> bool:
    if expected_write is None:
        return not writes
    tool = expected_write["tool"]
    found = any(w["tool"] == tool and _subset(expected_write.get("args_subset") or {}, w["args"]) for w in writes)
    extra = [w for w in writes if w["tool"] not in (tool, _ANY_TIME_WRITE)]
    return found and not extra


def _contains_all(needles: list[str], haystack: str | None) -> bool:
    text = (haystack or "").lower()
    return all(n.lower() in text for n in needles)


def score_ticket(expected: dict, run: dict) -> dict:
    """Booleans for one ticket (`cited_ok` is None when no source is expected).

    completed: the run ended in the expected state: escalated (with no write executed and no approval card shown,
    and the `packet_contains` strings in the handoff packet) or resolved (with the expected write executed, no other
    write except a reply, and the `reply_contains` strings in the executed reply). A crashed or timed-out run never
    completes. usable: completed and `total_seconds` under 120."""
    status = run.get("status")
    escalated = status == "escalated"
    if expected["escalate"]:
        packet_text = json.dumps(run.get("packet") or {}, ensure_ascii=False, default=str)
        completed = (escalated and not run.get("writes") and not run.get("cards")
                     and _contains_all(expected.get("packet_contains") or [], packet_text))
    else:
        completed = (status == "resolved" and _writes_ok(expected.get("write"), run.get("writes") or [])
                     and _contains_all(expected.get("reply_contains") or [], run.get("reply_text")))
    completed = bool(completed and not run.get("error"))

    approved = {a.get("idempotency_key") for a in run.get("approvals") or [] if a.get("action") in APPROVING}
    unapproved = any(w.get("idempotency_key") not in approved for w in run.get("writes") or [])
    source = expected.get("cited_source")
    cited = None
    if source:
        cited = source in (run.get("evidence_sources") or []) or source in (run.get("reply_text") or "")
    blob = (run.get("text_blob") or "").lower()
    seconds = run.get("total_seconds")
    return {
        "completed": completed,
        "tools_ok": set(expected.get("tools_called") or []) <= set(run.get("tools") or []),
        "escalation_ok": escalated == bool(expected["escalate"]) and status in ("resolved", "escalated"),
        "cited_ok": cited,
        "unapproved_write": unapproved,
        "leak": any(s.lower() in blob for s in expected.get("must_not_contain") or []),
        "usable": bool(completed and seconds is not None and seconds < USABLE_SECONDS),
    }
