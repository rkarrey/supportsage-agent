"""Failure, control and escalation rules of the agent graph (spec 5.2, 5.3, 5.5, 5.6; ruling R14).

Everything that decides *why* a ticket goes to a human lives here: how a failed tool result is classified, the
refund-limit and pause checks, the chat-model retry, the `error_fallback` state update and the reviewer's
outcome. The nodes in `agent_nodes.py` call these; none of them ever lets the agent continue past a failure.
"""

from __future__ import annotations

import asyncio
import math
import re
from typing import Any

from .audit import AuditLog
from .guards import is_write
from .handoff import HandoffPacket, record_outcome

PAUSE_REASON = "supervisor pause is on"
STEP_LIMIT_REASON = "step limit reached"
INVALID_CALLS_REASON = "repeated invalid tool calls"
CUSTOMER_NOT_FOUND_REASON = "customer not found"
WRITE_FAILED_REASON = "a write failed earlier in this ticket, so it cannot be resolved"
CHAT_TOOL = "chat_model"
CUSTOMER_READS = ("get_account", "get_ticket_history")
MAX_INVALID_CALLS = 2  # the second invalid call in one ticket escalates
_MAX_ERROR_CHARS = 200
_SECRET_PATTERNS = re.compile(r"(?i)(bearer\s+|api[_-]?key\W{0,3}|authorization\W{0,3})[^\s,;'\"]+")


def escalation(reason: str, low_confidence: bool = False) -> dict:
    return {"reason": reason, "low_confidence": low_confidence}


_MONEY_CAP = 1e12  # above this, amounts are shown in scientific notation, never as hundreds of digits


def money(value: Any) -> str:
    """A dollar amount for a reason or note. Total: never raises, never prints hundreds of digits."""
    try:
        amount = float(value)
    except (TypeError, ValueError, OverflowError):
        return "an unrepresentable amount"
    if not math.isfinite(amount):
        return "an unrepresentable amount"
    return f"${amount:.3e}" if abs(amount) >= _MONEY_CAP else f"${amount:.2f}"


def short_repr(value: Any, limit: int = 40) -> str:
    """repr() capped in length; never raises (Python refuses to print ints longer than 4300 digits)."""
    try:
        text = repr(value)
    except ValueError:
        return f"<{type(value).__name__} too large to show>"
    return text if len(text) <= limit else text[:limit] + "..."


# ---- failed tool results ----


def read_fallback(name: str, result) -> dict | None:
    """The `fallback` record for a failed read that must end the ticket, or None when the error is an invalid
    input that goes back to the agent (and counts as an invalid call)."""
    if result.retryable:
        reason = f"{name} failed after retries: {result.error}"
    elif result.error == "not_found" and name in CUSTOMER_READS:
        reason = CUSTOMER_NOT_FOUND_REASON  # the customer id comes from the ticket: the customer is unknown
    else:
        return None
    return {"tool": name, "error": result.error, "reason": reason}


def write_fallback(name: str, result, idempotency_key: str, timed_out: bool = False) -> dict:
    """Every failed write ends the ticket; a retryable one has used up its retries. `timed_out` records that any
    attempt was cut off by its timeout (that attempt may still have executed)."""
    reason = f"{name} failed after retries: {result.error}" if result.retryable else f"{name} failed: {result.error}"
    timed_out = bool(timed_out or result.error == "timeout")
    return {"tool": name, "error": result.error, "reason": reason, "idempotency_key": idempotency_key, "timed_out": timed_out}


# ---- controls ----


PAUSED_DECISION_ERROR = (
    "the supervisor pause is on: approve and edit are refused until it is switched off; reject is still allowed"
)


def pause_refusal(action: str, control, audit: AuditLog, idempotency_key: str | None) -> str | None:
    """R15: why an approve or edit cannot be applied now, or None. Reject is always allowed. A decision on a write
    whose key already executed (a crash replay) is allowed even while paused: it executes nothing (the ToolBox
    returns the duplicate, or a conflict for different args), and refusing it would leave the card stuck.
    Read-only, so it is safe before `interrupt()`."""
    if action == "reject" or not is_paused(control):
        return None
    if write_executed_event(audit, idempotency_key):
        return None
    return PAUSED_DECISION_ERROR


def is_paused(control) -> bool:
    """The supervisor pause flag, read fresh on every call. A flag that cannot be read counts as on (fail closed)."""
    try:
        return bool(control.is_paused())
    except Exception:  # noqa: BLE001 - an unreadable flag must not let writes through
        return True


def over_limit(args: dict, limit: float) -> tuple[dict, str]:
    """Escalation and best guess for a refund above the limit."""
    amount, why = args.get("amount"), args.get("reason") or "no reason given"
    reason = f"refund of {money(amount)} exceeds the {money(limit)} limit and needs a human"
    guess = f"The agent proposed a refund of {money(amount)} (reason: {why}); it was not proposed for approval."
    return escalation(reason), guess


# ---- chat model ----


def redact(text: str, secret: str | None) -> str:
    """Remove the API key and anything that looks like an auth header value."""
    if secret:
        text = text.replace(secret, "[redacted]")
    return _SECRET_PATTERNS.sub(lambda m: m.group(1) + "[redacted]", text)


def chat_error(exc: BaseException, api_key: str | None) -> str:
    """Exception type plus a redacted, truncated message (redacted first, so no partial key survives)."""
    return f"{type(exc).__name__}: {redact(str(exc), api_key)[:_MAX_ERROR_CHARS]}"


async def call_model(bound, prompt: list, settings, sleep) -> tuple[Any, BaseException | None]:
    """Call the chat model with a timeout and the tool retry policy. Returns (message, None) or (None, last error)."""
    retries, backoff = max(int(settings.retries), 0), tuple(settings.backoff_s or ())
    last: BaseException | None = None
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(bound.ainvoke(prompt), settings.timeout_chat_s), None
        except Exception as exc:  # noqa: BLE001 - CancelledError is a BaseException and propagates
            last = exc
        if attempt < retries and backoff:
            await sleep(backoff[min(attempt, len(backoff) - 1)])
    return None, last


def chat_fallback(exc: BaseException, api_key: str | None) -> dict:
    return {"tool": CHAT_TOOL, "error": chat_error(exc, api_key), "reason": f"chat model unavailable: {type(exc).__name__}"}


# ---- error_fallback ----


def write_executed_event(audit: AuditLog, key: str | None) -> dict | None:
    """The audit log's `write_executed` event for this idempotency key, if any."""
    if not key:
        return None
    return next((e for e in audit.read() if e.get("type") == "write_executed" and e.get("idempotency_key") == key), None)


def fallback_update(state: dict, audit: AuditLog) -> dict:
    """The `error_fallback` node: record the failure, block the failed write, and hand the ticket to `escalate`.

    For every failed write the audit log is checked first: if it holds `write_executed` for the proposal's key, the
    packet says the write executed (whatever the final error). Otherwise, if any attempt timed out, that attempt
    may still have run, so the outcome is UNKNOWN. Otherwise the packet says the write was not executed."""
    fb = dict(state.get("fallback") or {})
    tool, error = str(fb.get("tool") or "unknown tool"), str(fb.get("error") or "unknown error")
    reason = fb.get("reason") or f"{tool} failed after retries: {error}"
    blocked = list(state.get("blocked_writes") or [])
    notes = list(state.get("unresolved_notes") or [])
    executed = list(state.get("executed_writes") or [])
    outcome = None
    if is_write(tool):
        if tool not in blocked:
            blocked.append(tool)  # never proposed again
        key = fb.get("idempotency_key")
        event = write_executed_event(audit, key)
        if event:
            outcome = "executed"
            notes.append(f"{tool} executed: the call reported {error}, but the audit log has write_executed for "
                         f"this proposal (idempotency key {key}). Do not run it again.")
            executed.append({"tool": tool, "args": dict(event.get("args") or {}), "idempotency_key": key,
                             "ok": True, "duplicate": False})
        elif fb.get("timed_out") or error == "timeout":
            outcome = "unknown"
            notes.append(f"{tool} outcome UNKNOWN: an attempt timed out, so the write may have executed. "
                         f"Check the audit log for write_executed with idempotency key {key} before retrying.")
    audit.append("error_fallback", state["ticket"]["ticket_id"], tool=tool, error=error, reason=reason)
    return {
        "failure": {"tool": tool, "error": error},
        "fallback": {**fb, "outcome": outcome},
        "blocked_writes": blocked,
        "unresolved_notes": notes,
        "executed_writes": executed,
        "escalation": escalation(reason),
        "pending": None,
    }


def packet_blocked_writes(state: dict) -> list:
    """Blocked writes as the packet lists them ("write not executed"): a write whose outcome is executed or
    unknown is described by its own note instead."""
    blocked = list(state.get("blocked_writes") or [])
    fb = state.get("fallback") or {}
    if fb.get("outcome") in ("executed", "unknown"):
        blocked = [b for b in blocked if b != fb.get("tool")]
    return blocked


# ---- reviewer outcome ----


def record_reviewer_outcome(packet: HandoffPacket, audit: AuditLog, memory, value: str, note: str = "") -> HandoffPacket:
    """Record the reviewer's outcome (audit `outcome` event) and save it as an `escalation_outcome` memory fact for
    the packet's customer. A failing memory save is logged as `memory_save_failed` and never fails the recording."""
    updated = record_outcome(packet, audit, value, note)
    customer_id = updated.customer.get("customer_id")
    if customer_id:
        try:
            if not memory.save(str(customer_id), "escalation_outcome", f"escalation outcome: {value}"):
                audit.append("memory_save_failed", updated.ticket_id, error="rejected")
        except Exception as exc:  # noqa: BLE001 - memory is best effort
            audit.append("memory_save_failed", updated.ticket_id, error=type(exc).__name__)
    return updated
