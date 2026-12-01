"""Pure reads of the audit log for AgentService: which tickets are open, which escalations await a reviewer
outcome, and what a ticket executed. Every function skips events that are not dicts with a string ticket id."""

from __future__ import annotations

from .guards import INJECTED
from .metering import FINISH_EVENT


def _ok(event) -> bool:
    return isinstance(event, dict) and isinstance(event.get("ticket_id"), str)


def outcome_event(events: list, ticket_id: str) -> dict | None:
    return next((e for e in events if _ok(e) and e.get("type") == "outcome" and e["ticket_id"] == ticket_id), None)


def started(events: list, ticket_id: str) -> bool:
    return any(_ok(e) and e.get("type") == "ticket_started" and e["ticket_id"] == ticket_id for e in events)


def open_tickets(events: list) -> list[tuple[str, str]]:
    """(ticket_id, customer_id) of every started ticket with no `ticket_finished` event, in log order."""
    finished = {e["ticket_id"] for e in events if _ok(e) and e.get("type") == FINISH_EVENT}
    seen: dict[str, str] = {}
    for e in events:
        if _ok(e) and e.get("type") == "ticket_started" and e["ticket_id"] not in finished and e["ticket_id"] not in seen:
            seen[e["ticket_id"]] = str(e.get("customer_id", ""))
    return list(seen.items())


def awaiting_outcome(events: list) -> list[dict]:
    """Escalated tickets with an `escalation` event and no `outcome` event, newest escalation first:
    `{ticket_id, customer_id, reason}`."""
    customers = {e["ticket_id"]: str(e.get("customer_id", "")) for e in events
                 if _ok(e) and e.get("type") == "ticket_started"}
    decided = {e["ticket_id"] for e in events if _ok(e) and e.get("type") == "outcome"}
    latest: dict[str, dict] = {}
    for e in events:
        if _ok(e) and e.get("type") == "escalation" and e["ticket_id"] not in decided:
            latest.pop(e["ticket_id"], None)  # keep insertion order = position of the last escalation
            latest[e["ticket_id"]] = e
    out = []
    for tid, e in reversed(latest.items()):
        packet = e.get("packet") if isinstance(e.get("packet"), dict) else {}
        customer = (packet.get("customer") or {}).get("customer_id") if isinstance(packet.get("customer"), dict) else None
        out.append({"ticket_id": tid, "customer_id": str(customer or customers.get(tid, "")),
                    "reason": str(e.get("reason", ""))})
    return out


def run_info(events: list, ticket_id: str) -> dict:
    """The ticket's executed writes (`{tool, args}` without ids or keys) and its `ticket_finished` event or None.
    `create_ticket` logs `write_executed` under the NEW ticket's id, so writes are matched by the idempotency keys
    of this ticket's approval events as well as by ticket id."""
    own = [e for e in events if _ok(e) and e["ticket_id"] == ticket_id]
    keys = {e.get("idempotency_key") for e in own if e.get("type") == "approval"} - {None}
    writes = [
        {"tool": e.get("tool"), "args": {k: v for k, v in (e.get("args") or {}).items() if k not in INJECTED}}
        for e in events
        if _ok(e) and e.get("type") == "write_executed" and (e["ticket_id"] == ticket_id or e.get("idempotency_key") in keys)
    ]
    finish = next((e for e in own if e.get("type") == FINISH_EVENT), None)
    return {"writes": writes, "finish": finish}
